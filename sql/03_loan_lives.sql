-- The life of every earlier loan with dates: how many instalments were planned, how many were lived through, and did it end before its time?
-- The file writes 365243 for "hasn't happened yet". Such a loan is still running, and we know only that it has lasted until today (censored).
with dated as (
  select sk_id_prev, sk_id_curr, name_contract_type, amt_credit, amt_annuity, cnt_payment, rate_down_payment, name_yield_group, channel_type,
         name_client_type, nflag_insured_on_approval, days_decision, days_first_due, days_last_due, days_last_due_1st_version,
         round((days_last_due_1st_version - days_first_due) / 30.0)::int + 1 as planned
  from earlier
  where name_contract_status = 'Approved' and name_contract_type in ('Cash loans', 'Consumer loans')
    and days_first_due < 0 and days_last_due_1st_version <> 365243 and cnt_payment between 4 and 60 and amt_annuity > 0 and amt_credit > 0),
lived as (
  select *, case when days_last_due = 365243 then least(floor(-days_first_due / 30.0)::int + 1, planned - 1)
                 else round((days_last_due - days_first_due) / 30.0)::int + 1 end as months
  from dated where planned between 4 and 60 and abs(planned - cnt_payment) <= 1)
select sk_id_prev as loan, sk_id_curr as id, planned, least(months, planned)::int as months,
  (days_last_due <> 365243 and months < planned)::int as early,
  (days_last_due = 365243)::int as running,
  (name_contract_type = 'Cash loans')::int as cash,
  amt_credit as credit, amt_annuity as instalment, amt_credit / amt_annuity as credit_to_instalment,
  coalesce(rate_down_payment, 0) as down_payment, coalesce(nflag_insured_on_approval, 0)::int as insured,
  case name_yield_group when 'low_action' then 0 when 'low_normal' then 1 when 'middle' then 2 when 'high' then 3 end as price_level,
  (name_client_type = 'New')::int as new_client, (channel_type = 'Credit and cash offices')::int as at_the_office,
  -days_decision / 365.25 as years_ago
from lived where months >= 1
order by loan;
