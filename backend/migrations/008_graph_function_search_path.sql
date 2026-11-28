-- Harden the existing NOVA graph timestamp trigger function.
create or replace function public.nova_graph_touch_updated_at()
returns trigger
language plpgsql
set search_path = ''
as $$
begin
    new.updated_at = now();
    return new;
end;
$$;

revoke all on function public.nova_graph_touch_updated_at() from public, anon, authenticated, service_role;
