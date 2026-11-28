-- Add explicit assumption ledger counts to NOVA's private evaluation records.
alter table public.nova_evaluation_records
    add column if not exists assumption_count integer not null default 0
    check (assumption_count >= 0);
