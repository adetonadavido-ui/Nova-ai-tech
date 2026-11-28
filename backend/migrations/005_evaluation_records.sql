-- Owner-scoped, privacy-preserving NOVA orchestration evaluation metrics.
create table if not exists public.nova_evaluation_records (
    id uuid primary key default gen_random_uuid(),
    owner_id uuid not null references auth.users(id) on delete cascade,
    plan_id text not null,
    model text not null,
    complexity text not null check (complexity in ('direct', 'multi_step')),
    planned_task_count integer not null default 0 check (planned_task_count >= 0),
    planned_tool_count integer not null default 0 check (planned_tool_count >= 0),
    workstream_count integer not null default 0 check (workstream_count >= 0),
    connected_tool_count integer not null default 0 check (connected_tool_count >= 0),
    evidence_count integer not null default 0 check (evidence_count >= 0),
    assumption_count integer not null default 0 check (assumption_count >= 0),
    retrieved_evidence_count integer not null default 0 check (retrieved_evidence_count >= 0),
    answer_characters integer not null default 0 check (answer_characters >= 0),
    completion_status text not null,
    user_rating smallint null check (user_rating between 1 and 5),
    user_feedback text not null default '' check (char_length(user_feedback) <= 1000),
    created_at timestamptz not null default now()
);

create index if not exists nova_evaluation_records_owner_created_idx
    on public.nova_evaluation_records (owner_id, created_at desc);

alter table public.nova_evaluation_records enable row level security;

drop policy if exists "Users can read their own NOVA evaluations" on public.nova_evaluation_records;
create policy "Users can read their own NOVA evaluations"
    on public.nova_evaluation_records for select to authenticated
    using ((select auth.uid()) = owner_id);

drop policy if exists "Users can insert their own NOVA evaluations" on public.nova_evaluation_records;
create policy "Users can insert their own NOVA evaluations"
    on public.nova_evaluation_records for insert to authenticated
    with check ((select auth.uid()) = owner_id);

drop policy if exists "Users can update their own NOVA evaluation feedback" on public.nova_evaluation_records;
create policy "Users can update their own NOVA evaluation feedback"
    on public.nova_evaluation_records for update to authenticated
    using ((select auth.uid()) = owner_id)
    with check ((select auth.uid()) = owner_id);

-- The Data API now requires explicit grants for newly created public tables.
revoke all on table public.nova_evaluation_records from anon, authenticated, public;
grant select, insert on table public.nova_evaluation_records to authenticated;
grant update (user_rating, user_feedback) on table public.nova_evaluation_records to authenticated;

comment on table public.nova_evaluation_records is
    'Stores aggregate orchestration metrics and optional user feedback only; prompts and model answers are not stored.';
