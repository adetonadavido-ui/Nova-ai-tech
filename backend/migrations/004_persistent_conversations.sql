-- Private persistent NOVA conversation history.
create table if not exists public.nova_conversations (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
  title text not null check (char_length(title) between 1 and 120),
  messages jsonb not null default '[]'::jsonb
    check (jsonb_typeof(messages) = 'array' and jsonb_array_length(messages) <= 100),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index if not exists nova_conversations_owner_updated_idx
  on public.nova_conversations(owner_id, updated_at desc);
alter table public.nova_conversations enable row level security;
grant select, insert, update, delete on public.nova_conversations to authenticated;
create policy "Owners read their NOVA conversations" on public.nova_conversations
  for select to authenticated using ((select auth.uid()) = owner_id);
create policy "Owners create their NOVA conversations" on public.nova_conversations
  for insert to authenticated with check ((select auth.uid()) = owner_id);
create policy "Owners update their NOVA conversations" on public.nova_conversations
  for update to authenticated using ((select auth.uid()) = owner_id)
  with check ((select auth.uid()) = owner_id);
create policy "Owners delete their NOVA conversations" on public.nova_conversations
  for delete to authenticated using ((select auth.uid()) = owner_id);
