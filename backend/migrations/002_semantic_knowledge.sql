-- NOVA AI semantic and hybrid knowledge retrieval.
-- Applied to the dedicated NOVA project; never apply to APEX FOOTBALL.
create schema if not exists extensions;
create extension if not exists vector with schema extensions;

alter table public.nova_document_chunks
  add column if not exists embedding extensions.vector(1536);
alter table public.nova_document_chunks
  add column if not exists embedding_model text;

create index if not exists nova_chunks_embedding_hnsw_idx
  on public.nova_document_chunks using hnsw (embedding extensions.vector_cosine_ops)
  where embedding is not null;

create or replace function public.search_nova_knowledge_semantic(
  query_embedding extensions.vector(1536),
  match_limit integer default 8
)
returns table (
  chunk_id uuid,
  document_id uuid,
  filename text,
  chunk_content text,
  similarity real
)
language sql
stable
security invoker
set search_path = ''
as $$
  select c.id, d.id, d.filename, c.content,
         (1 - (c.embedding OPERATOR(extensions.<=>) query_embedding))::real as similarity
  from public.nova_document_chunks c
  join public.nova_documents d on d.id = c.document_id
  where d.owner_id = (select auth.uid())
    and c.embedding is not null
  order by c.embedding OPERATOR(extensions.<=>) query_embedding
  limit least(greatest(match_limit, 1), 20);
$$;

grant select, insert, update, delete on public.nova_document_chunks to authenticated;
grant execute on function public.search_nova_knowledge_semantic(extensions.vector, integer) to authenticated;
