-- NOVA AI private knowledge base foundation.
-- Apply only to a dedicated NOVA Supabase project after reviewing the target.
create table if not exists public.nova_documents (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
  filename text not null check (char_length(filename) between 1 and 255),
  mime_type text not null,
  storage_path text not null unique,
  status text not null default 'uploaded'
    check (status in ('uploaded', 'processing', 'ready', 'failed')),
  created_at timestamptz not null default now()
);

create table if not exists public.nova_document_chunks (
  id uuid primary key default gen_random_uuid(),
  document_id uuid not null references public.nova_documents(id) on delete cascade,
  chunk_index integer not null check (chunk_index >= 0),
  content text not null check (char_length(content) between 1 and 12000),
  search_vector tsvector generated always as (to_tsvector('simple', content)) stored,
  created_at timestamptz not null default now(),
  unique (document_id, chunk_index)
);

create index if not exists nova_documents_owner_created_idx
  on public.nova_documents(owner_id, created_at desc);
create index if not exists nova_chunks_search_idx
  on public.nova_document_chunks using gin(search_vector);
create index if not exists nova_chunks_document_idx
  on public.nova_document_chunks(document_id, chunk_index);

alter table public.nova_documents enable row level security;
alter table public.nova_document_chunks enable row level security;
grant select, insert, update, delete on public.nova_documents to authenticated;
grant select, insert, delete on public.nova_document_chunks to authenticated;

create policy "Owners read their NOVA documents"
on public.nova_documents for select to authenticated
using ((select auth.uid()) = owner_id);
create policy "Owners create their NOVA documents"
on public.nova_documents for insert to authenticated
with check ((select auth.uid()) = owner_id);
create policy "Owners update their NOVA documents"
on public.nova_documents for update to authenticated
using ((select auth.uid()) = owner_id)
with check ((select auth.uid()) = owner_id);
create policy "Owners delete their NOVA documents"
on public.nova_documents for delete to authenticated
using ((select auth.uid()) = owner_id);

create policy "Owners read their NOVA chunks"
on public.nova_document_chunks for select to authenticated
using (exists (
  select 1 from public.nova_documents d
  where d.id = document_id and d.owner_id = (select auth.uid())
));
create policy "Owners create their NOVA chunks"
on public.nova_document_chunks for insert to authenticated
with check (exists (
  select 1 from public.nova_documents d
  where d.id = document_id and d.owner_id = (select auth.uid())
));
create policy "Owners delete their NOVA chunks"
on public.nova_document_chunks for delete to authenticated
using (exists (
  select 1 from public.nova_documents d
  where d.id = document_id and d.owner_id = (select auth.uid())
));

insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('nova-knowledge', 'nova-knowledge', false, 5242880,
  array['text/plain','text/markdown','application/pdf','application/vnd.openxmlformats-officedocument.wordprocessingml.document'])
on conflict (id) do update set public = false, file_size_limit = 5242880,
  allowed_mime_types = excluded.allowed_mime_types;

create policy "Owners upload NOVA knowledge files"
on storage.objects for insert to authenticated
with check (
  bucket_id = 'nova-knowledge'
  and (storage.foldername(name))[1] = (select auth.uid())::text
);
create policy "Owners read NOVA knowledge files"
on storage.objects for select to authenticated
using (
  bucket_id = 'nova-knowledge'
  and (storage.foldername(name))[1] = (select auth.uid())::text
);
create policy "Owners delete NOVA knowledge files"
on storage.objects for delete to authenticated
using (
  bucket_id = 'nova-knowledge'
  and (storage.foldername(name))[1] = (select auth.uid())::text
);

create or replace function public.search_nova_knowledge(
  search_query text,
  match_limit integer default 5
)
returns table (
  chunk_id uuid,
  document_id uuid,
  filename text,
  chunk_content text,
  rank real
)
language sql
stable
security invoker
set search_path = ''
as $$
  select c.id, d.id, d.filename, c.content,
         ts_rank(c.search_vector, websearch_to_tsquery('simple', search_query)) as rank
  from public.nova_document_chunks c
  join public.nova_documents d on d.id = c.document_id
  where d.owner_id = (select auth.uid())
    and c.search_vector @@ websearch_to_tsquery('simple', search_query)
  order by rank desc, c.chunk_index asc
  limit least(greatest(match_limit, 1), 20);
$$;
grant execute on function public.search_nova_knowledge(text, integer) to authenticated;
