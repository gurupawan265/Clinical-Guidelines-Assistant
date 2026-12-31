-- Specialist Directory, Server-Enforced Roles & Appointment Requests (with RLS)
-- Zero chat message storage (guest-only chats remain unsaved).
-- Run this in the Supabase SQL Editor before enabling Supabase-backed directory mode.

-- 1. Profiles table (roles are strictly server-controlled; default is 'patient')
create table if not exists public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  email text not null,
  display_name text not null default '',
  role text not null default 'patient' check (role in ('patient', 'doctor', 'admin')),
  created_at timestamptz not null default now()
);

alter table public.profiles enable row level security;

-- Users can read their own profile; admins can read all profiles.
create policy "profiles_select_own_or_admin"
  on public.profiles for select
  using (
    auth.uid() = id
    or exists (
      select 1 from public.profiles p
      where p.id = auth.uid() and p.role = 'admin'
    )
  );

-- Users can insert ONLY their own profile as 'patient' (never self-assign 'admin' or 'doctor').
create policy "profiles_insert_patient_only"
  on public.profiles for insert
  with check (auth.uid() = id and role = 'patient');

-- Users can update only display_name on their own row; role stays immutable unless service_role/admin changes it.
create policy "profiles_update_own_no_role_change"
  on public.profiles for update
  using (auth.uid() = id)
  with check (
    auth.uid() = id
    and role = (select p.role from public.profiles p where p.id = auth.uid())
  );

-- 2. Demo / Specialist Directory table
create table if not exists public.doctors (
  id text primary key,
  user_id uuid references public.profiles(id) on delete set null,
  display_name text not null,
  specialty text not null,
  categories text[] not null default '{}',
  languages text[] not null default '{}',
  availability text not null default '',
  bio text not null default '',
  is_demo boolean not null default true,
  created_at timestamptz not null default now()
);

alter table public.doctors enable row level security;

-- Public read access for the directory listing.
create policy "doctors_public_read"
  on public.doctors for select
  using (true);

-- Only admins can insert/update/delete doctor records directly.
create policy "doctors_admin_write"
  on public.doctors for all
  using (
    exists (
      select 1 from public.profiles p
      where p.id = auth.uid() and p.role = 'admin'
    )
  )
  with check (
    exists (
      select 1 from public.profiles p
      where p.id = auth.uid() and p.role = 'admin'
    )
  );

-- 3. Appointment Requests table (no live chat or payments)
create table if not exists public.appointment_requests (
  id uuid primary key default gen_random_uuid(),
  patient_id uuid not null references public.profiles(id) on delete cascade,
  doctor_id text not null references public.doctors(id) on delete cascade,
  topic_category text not null,
  preferred_date text not null,
  note text not null default '',
  status text not null default 'pending' check (status in ('pending', 'accepted', 'declined')),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists idx_appt_patient_id on public.appointment_requests(patient_id);
create index if not exists idx_appt_doctor_id on public.appointment_requests(doctor_id);

alter table public.appointment_requests enable row level security;

-- Patients read own sent requests; assigned doctors read their own incoming requests; admins read all.
create policy "appt_select_authorized"
  on public.appointment_requests for select
  using (
    auth.uid() = patient_id
    or exists (
      select 1 from public.doctors d
      where d.id = appointment_requests.doctor_id and d.user_id = auth.uid()
    )
    or exists (
      select 1 from public.profiles p
      where p.id = auth.uid() and p.role = 'admin'
    )
  );

-- Only the authenticated patient can create a pending request for themselves.
create policy "appt_insert_patient"
  on public.appointment_requests for insert
  with check (
    auth.uid() = patient_id
    and status = 'pending'
    and exists (
      select 1 from public.profiles p
      where p.id = auth.uid() and p.role = 'patient'
    )
  );

-- Only the assigned doctor (or an admin) can update request status to accepted/declined.
create policy "appt_update_assigned_doctor_or_admin"
  on public.appointment_requests for update
  using (
    exists (
      select 1 from public.doctors d
      where d.id = appointment_requests.doctor_id and d.user_id = auth.uid()
    )
    or exists (
      select 1 from public.profiles p
      where p.id = auth.uid() and p.role = 'admin'
    )
  )
  with check (status in ('accepted', 'declined'));
