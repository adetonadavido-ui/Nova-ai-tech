-- NOVA v3.1 user-scoped knowledge graph.
-- RLS and explicit Data API grants are kept together.
create table if not exists public.nova_graph_entities (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references auth.users(id) on delete cascade,
    canonical_name text not null check (char_length(canonical_name) between 1 and 160),
    entity_type text not null check (entity_type in ('person','organization','concept','place','event','product','document','other')),
    description text not null default '' check (char_length(description) <= 1200),
    source_label text not null check (char_length(source_label) between 1 and 160),
    evidence_note text not null check (char_length(evidence_note) between 8 and 1200),
    evidence_url text,
    evidence_sha256 text not null check (evidence_sha256 ~ '^[a-f0-9]{64}$'),
    review_status text not null default 'needs_review' check (review_status in ('needs_review','reviewed_supported','rejected')),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    unique (user_id, canonical_name, entity_type),
    unique (user_id, id)
);

create table if not exists public.nova_graph_relationships (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references auth.users(id) on delete cascade,
    subject_id uuid not null,
    predicate text not null check (predicate in ('works_at','created','located_in','part_of','related_to','studies','occurred_at','uses','depends_on','contradicts','supports','other')),
    object_id uuid not null,
    evidence_note text not null check (char_length(evidence_note) between 8 and 1200),
    source_label text not null check (char_length(source_label) between 1 and 160),
    evidence_sha256 text not null check (evidence_sha256 ~ '^[a-f0-9]{64}$'),
    review_status text not null default 'needs_review' check (review_status in ('needs_review','reviewed_supported','rejected')),
    created_at timestamptz not null default now(),
    check (subject_id <> object_id),
    foreign key (user_id, subject_id) references public.nova_graph_entities(user_id, id) on delete cascade,
    foreign key (user_id, object_id) references public.nova_graph_entities(user_id, id) on delete cascade
);

create index if not exists nova_graph_entities_user_created_idx
    on public.nova_graph_entities(user_id, created_at desc);
create index if not exists nova_graph_relationships_user_created_idx
    on public.nova_graph_relationships(user_id, created_at desc);
create index if not exists nova_graph_relationships_subject_idx
    on public.nova_graph_relationships(user_id, subject_id);
create index if not exists nova_graph_relationships_object_idx
    on public.nova_graph_relationships(user_id, object_id);

alter table public.nova_graph_entities enable row level security;
alter table public.nova_graph_relationships enable row level security;

revoke all on table public.nova_graph_entities from anon, authenticated, service_role;
revoke all on table public.nova_graph_relationships from anon, authenticated, service_role;
grant select, insert, update, delete on table public.nova_graph_entities to authenticated;
grant select, insert, update, delete on table public.nova_graph_entities to service_role;
grant select, insert, update, delete on table public.nova_graph_relationships to authenticated;
grant select, insert, update, delete on table public.nova_graph_relationships to service_role;

drop policy if exists "Users manage own NOVA graph entities" on public.nova_graph_entities;
drop policy if exists "NOVA graph entities select own" on public.nova_graph_entities;
drop policy if exists "NOVA graph entities insert own" on public.nova_graph_entities;
drop policy if exists "NOVA graph entities update own" on public.nova_graph_entities;
drop policy if exists "NOVA graph entities delete own" on public.nova_graph_entities;
create policy "NOVA graph entities select own"
    on public.nova_graph_entities for select to authenticated
    using ((select auth.uid()) = user_id);
create policy "NOVA graph entities insert own"
    on public.nova_graph_entities for insert to authenticated
    with check ((select auth.uid()) = user_id);
create policy "NOVA graph entities update own"
    on public.nova_graph_entities for update to authenticated
    using ((select auth.uid()) = user_id)
    with check ((select auth.uid()) = user_id);
create policy "NOVA graph entities delete own"
    on public.nova_graph_entities for delete to authenticated
    using ((select auth.uid()) = user_id);

drop policy if exists "Users manage own NOVA graph relationships" on public.nova_graph_relationships;
drop policy if exists "NOVA graph relationships select own" on public.nova_graph_relationships;
drop policy if exists "NOVA graph relationships insert own" on public.nova_graph_relationships;
drop policy if exists "NOVA graph relationships update own" on public.nova_graph_relationships;
drop policy if exists "NOVA graph relationships delete own" on public.nova_graph_relationships;
create policy "NOVA graph relationships select own"
    on public.nova_graph_relationships for select to authenticated
    using ((select auth.uid()) = user_id);
create policy "NOVA graph relationships insert own"
    on public.nova_graph_relationships for insert to authenticated
    with check ((select auth.uid()) = user_id);
create policy "NOVA graph relationships update own"
    on public.nova_graph_relationships for update to authenticated
    using ((select auth.uid()) = user_id)
    with check ((select auth.uid()) = user_id);
create policy "NOVA graph relationships delete own"
    on public.nova_graph_relationships for delete to authenticated
    using ((select auth.uid()) = user_id);

create or replace function public.nova_graph_touch_updated_at()
returns trigger language plpgsql set search_path = '' as $
begin
    new.updated_at = now();
    return new;
end;
$$;
revoke all on function public.nova_graph_touch_updated_at() from public, anon, authenticated, service_role;

drop trigger if exists nova_graph_entities_touch on public.nova_graph_entities;
create trigger nova_graph_entities_touch before update on public.nova_graph_entities
for each row execute function public.nova_graph_touch_updated_at();

comment on table public.nova_graph_entities is
'Private, user-owned entity candidates. Evidence hashes preserve provenance; new entries require human review.';
comment on table public.nova_graph_relationships is
'Private, user-owned relationship candidates. No relationship is considered verified on insertion.';
