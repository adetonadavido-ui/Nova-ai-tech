-- NOVA v3.3: user-controlled, multi-item memory.
-- This table is intentionally separate from chat transcripts and evaluation records.
create table if not exists public.nova_memory_items (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references auth.users(id) on delete cascade,
    category text not null check (category in ('preference','goal','project','learning','workflow','other')),
    title text not null check (char_length(title) between 1 and 120),
    content text not null check (char_length(content) between 1 and 1500),
    source_type text not null default 'user_explicit' check (source_type = 'user_explicit'),
    status text not null default 'active' check (status in ('active','archived')),
    use_in_chat boolean not null default false,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    unique (user_id, id)
);

create index if not exists nova_memory_items_user_status_idx
    on public.nova_memory_items(user_id, status, updated_at desc);

alter table public.nova_memory_items enable row level security;
revoke all on table public.nova_memory_items from anon, authenticated, service_role;
grant select, insert, update, delete on table public.nova_memory_items to authenticated;

drop policy if exists "NOVA memory items select own" on public.nova_memory_items;
drop policy if exists "NOVA memory items insert own" on public.nova_memory_items;
drop policy if exists "NOVA memory items update own" on public.nova_memory_items;
drop policy if exists "NOVA memory items delete own" on public.nova_memory_items;
create policy "NOVA memory items select own"
    on public.nova_memory_items for select to authenticated
    using ((select auth.uid()) = user_id);
create policy "NOVA memory items insert own"
    on public.nova_memory_items for insert to authenticated
    with check ((select auth.uid()) = user_id);
create policy "NOVA memory items update own"
    on public.nova_memory_items for update to authenticated
    using ((select auth.uid()) = user_id)
    with check ((select auth.uid()) = user_id);
create policy "NOVA memory items delete own"
    on public.nova_memory_items for delete to authenticated
    using ((select auth.uid()) = user_id);

drop trigger if exists nova_memory_items_touch on public.nova_memory_items;
create trigger nova_memory_items_touch before update on public.nova_memory_items
for each row execute function public.nova_graph_touch_updated_at();

comment on table public.nova_memory_items is
'User-explicit memory items. Never auto-created from chat; use_in_chat is off by default; users can edit, archive or delete their own entries.';
