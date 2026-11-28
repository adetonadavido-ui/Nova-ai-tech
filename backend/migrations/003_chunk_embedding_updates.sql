-- Permit authenticated owners to backfill embeddings on their own chunks.
grant update on public.nova_document_chunks to authenticated;

create policy "Owners update their NOVA chunks"
on public.nova_document_chunks for update to authenticated
using (exists (
  select 1 from public.nova_documents d
  where d.id = document_id and d.owner_id = (select auth.uid())
))
with check (exists (
  select 1 from public.nova_documents d
  where d.id = document_id and d.owner_id = (select auth.uid())
));
