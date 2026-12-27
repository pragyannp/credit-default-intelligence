-- What has to be true before anything is learnt. Every row says what was looked at, what was found, and whether it is as expected.
with a as (
  select count(*) n, count(distinct sk_id_curr) people, avg(target) bad, count(target) known,
         sum((days_employed = 365243)::int) thousand_years, sum((days_employed = 365243 and name_income_type in ('Pensioner', 'Unemployed'))::int) of_them_without_work,
         sum((code_gender is null)::int) no_gender, max(days_birth) youngest, sum((amt_annuity is null or amt_annuity <= 0)::int) no_instalment,
         max(amt_income_total) top_income, median(amt_income_total) usual_income
  from applications),
p as (
  select count(*) n, count(distinct sk_id_prev) loans, avg((name_contract_status = 'Approved')::int) approved,
         sum((days_last_due = 365243)::int) still_running, sum((days_decision > 0)::int) from_the_future
  from earlier),
m as (select count(distinct e.sk_id_curr) known, count(distinct a.sk_id_curr) people from applications a left join earlier e using (sk_id_curr))
select 'Every applicant appears once' as looked_at, (n - people)::double as found, n = people as fine from a
union all select 'Every applicant has an outcome (missing)', n - known, n = known from a
union all select 'Share with payment difficulties', round(bad, 4), bad between 0.07 and 0.09 from a
union all select 'People "employed for 1,000 years" (the file writes 365243 days)', thousand_years, false from a
union all select 'of them pensioners or without work', of_them_without_work, of_them_without_work = thousand_years from a
union all select 'Applicants without a gender in the file', no_gender, no_gender < 10 from a
union all select 'Youngest applicant, in years', round(-youngest / 365.25, 1), youngest <= -365.25 * 18 from a
union all select 'Applications without an instalment', no_instalment, no_instalment < 100 from a
union all select 'Highest income over the usual one, in times', round(top_income / usual_income), false from a
union all select 'Every earlier application appears once', n - loans, n = loans from p
union all select 'Share of earlier applications that were approved', round(approved, 3), approved between 0.5 and 0.7 from p
union all select 'Earlier loans that are still running', still_running, true from p
union all select 'Earlier decisions dated after the new application', from_the_future, from_the_future = 0 from p
union all select 'Share of applicants with an earlier application', round(known / people, 3), known / people > 0.9 from m;
