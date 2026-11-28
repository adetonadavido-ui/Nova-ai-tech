-- Apply ONLY to a dedicated NOVA Supabase project after it is created.
create extension if not exists vector with schema extensions;

create table if not exists public.nova_documents (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id) on delete cascade default auth.uid(),
  name text not null,
  mime_type text not null,
  storage_path text not null unique,
  status text not null default 'uploaded'
    check (status in ('uploaded','processing','ready','failed')),
  created_at timestamptz not null default now()
);

create table if not exists public.nova_document_chunks (
  id uuid primary key default gen_random_uuid(),
  document_id uuid not null references public.nova_documents(id) on delete cascade,
  owner_id uuid not null references auth.users(id) on delete cascade default auth.uid(),
  chunk_index integer not null check (chunk_index >= 0),
  content text not null,
  embedding extensions.vector(1536),
  created_at timestamptz not null default now(),
  unique(document_id, chunk_index)
);

alter table public.nova_documents enable row level security;
alter table public.nova_document_chunks enable row level security;

grant select, insert, update, delete on public.nova_documents to authenticated;
grant select, insert, update, delete on public.nova_document_chunks to authenticated;

create policy "NOVA owners manage their documents"
on public.nova_documents for all to authenticated
using ((select auth.uid()) = owner_id)
with check ((select auth.uid()) = owner_id);

create policy "NOVA owners manage their document chunks"
on public.nova_document_chunks for all to authenticated
using ((select auth.uid()) = owner_id)
with check (
  (select auth.uid()) = owner_id
  and exists (
    select 1 from public.nova_documents d
    where d.id = document_id and d.owner_id = (select auth.uid())
  )
);

create index if not exists nova_document_chunks_document_idx
on public.nova_document_chunks(document_id, chunk_index);

create or replace function public.match_nova_document_chunks(
  query_embedding extensions.vector(1536),
  match_count integer default 5,
  match_threshold double precision default 0.25
)
returns table (
  chunk_id uuid,
  document_id uuid,
  document_name text,
  content text,
  similarity double precision
)
language sql
stable
set search_path = ''
as $$
  select c.id, c.document_id, d.name, c.content,
         1 - (c.embedding <=> query_embedding) as similarity
  from public.nova_document_chunks c
  join public.nova_documents d on d.id = c.document_id
  where c.owner_id = (select auth.uid())
    and d.owner_id = (select auth.uid())
    and c.embedding is not null
    and 1 - (c.embedding <=> query_embedding) >= match_threshold
  order by c.embedding <=> query_embedding
  limit greatest(1, least(match_count, 20));
$$;

revoke all on function public.match_nova_document_chunks(extensions.vector, integer, double precision) from public;
grant execute on function public.match_nova_document_chunks(extensions.vector, integer, double precision) to authenticated;

-- Newly created public tables are not automatically exposed through the Data API.
-- These explicit grants expose access only to authenticated users; RLS limits rows to each owner.
