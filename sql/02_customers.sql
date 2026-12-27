-- One row for every applicant, with what was known on the day of the application.
-- Columns that start with "p_" are protected. They are there to test the model and never go into it.
with past as (
  select sk_id_curr,
    count(*)                                                              as earlier_applications,
    sum((name_contract_status = 'Approved')::int)                         as earlier_approved,
    sum((name_contract_status = 'Refused')::int)                          as earlier_refused,
    avg((name_contract_status = 'Refused')::int)                          as refused_share,
    sum((name_contract_status = 'Refused' and days_decision > -365)::int) as refused_last_year,
    sum((name_contract_status = 'Canceled')::int)                         as earlier_cancelled,
    count(*) filter (code_reject_reason in ('SCO', 'SCOFR'))                as refused_for_score,
    count(*) filter (code_reject_reason = 'LIMIT')                         as refused_for_limit,
    -max(days_decision) / 365.25                                          as years_since_last,
    -min(days_decision) / 365.25                                          as years_known,
    arg_max((name_contract_status = 'Refused')::int, days_decision * 1e8 + sk_id_prev) as last_was_refused,
    avg(case when name_contract_status = 'Approved' and amt_application > 0 then amt_credit / amt_application end) as granted_to_asked,
    avg(case when name_contract_status = 'Approved' then rate_down_payment end)      as down_payment,
    avg(case when name_contract_status = 'Approved' then cnt_payment end)            as usual_term,
    avg(case when name_contract_status = 'Approved' then nflag_insured_on_approval end) as insured_share,
    avg(case when name_contract_status = 'Approved' then (name_yield_group = 'high')::int end) as dear_share,
    sum((name_contract_status = 'Approved' and name_contract_type = 'Consumer loans')::int)  as consumer_loans,
    sum((name_contract_status = 'Approved' and name_contract_type = 'Cash loans')::int)      as cash_loans,
    sum((name_contract_status = 'Approved' and name_contract_type = 'Revolving loans')::int) as cards,
    sum((name_contract_status = 'Approved' and days_termination = 365243)::int)               as loans_running,
    sum(case when name_contract_status = 'Approved' and days_termination = 365243 then amt_annuity else 0 end) as instalments_running,
    max(case when name_contract_status = 'Approved' and days_last_due = 365243 and days_last_due_1st_version <> 365243
             then greatest(days_last_due_1st_version, 0) / 30 end)                            as months_left,
    avg(case when name_contract_status = 'Approved' and days_last_due <> 365243 and days_last_due_1st_version <> 365243
             then (days_last_due < days_last_due_1st_version)::int end)                       as closed_early,
    avg(case when name_contract_status = 'Approved' and days_termination <> 365243 and days_last_due <> 365243
             then least(days_termination - days_last_due, 120) end)                           as days_to_close,
    sum(case when name_contract_status = 'Approved' and days_first_due < 0 and days_last_due_1st_version <> 365243
             then (least(case when days_last_due = 365243 then 0 else days_last_due end, 0) - days_first_due) / 30 + 1 end) as months_paid,
    coalesce(sum(amt_application) filter (days_decision > -365), 0)                           as asked_last_year,
    max(amt_credit) filter (name_contract_status = 'Approved')                                as largest_loan,
    avg(amt_annuity) filter (name_contract_status = 'Approved')                               as usual_instalment,
    arg_max(case name_yield_group when 'low_action' then 0 when 'low_normal' then 1 when 'middle' then 2 when 'high' then 3 end, days_decision * 1e8 + sk_id_prev)
      filter (name_contract_status = 'Approved')                                              as last_price_level
  from earlier group by sk_id_curr)
select a.sk_id_curr as id, a.target as bad,
  -- protected, only for the tests
  a.code_gender as p_gender, floor(-a.days_birth / 365.25)::int as p_age, a.name_family_status as p_family, a.cnt_children::int as p_children,
  a.name_income_type as p_income_type,
  -- the loan
  (a.name_contract_type = 'Revolving loans')::int as revolving,
  a.amt_credit as credit, a.amt_annuity as instalment, a.amt_goods_price as goods_price,
  a.amt_credit / a.amt_annuity as credit_to_instalment,
  a.amt_goods_price / a.amt_credit as goods_to_credit,
  -- the money
  least(a.amt_income_total, 3e6) as income,
  a.amt_credit / a.amt_income_total as credit_to_income,
  a.amt_annuity / a.amt_income_total as instalment_to_income,
  (a.amt_annuity + coalesce(p.instalments_running, 0)) / a.amt_income_total as burden,
  -- the scores of the credit bureaus
  a.ext_source_1 as score_1, a.ext_source_2 as score_2, a.ext_source_3 as score_3,
  list_avg([a.ext_source_1, a.ext_source_2, a.ext_source_3]) as score_mean,
  list_min([a.ext_source_1, a.ext_source_2, a.ext_source_3]) as score_low,
  list_max([a.ext_source_1, a.ext_source_2, a.ext_source_3]) as score_high,
  -- how settled somebody is
  case when a.days_employed <> 365243 then -a.days_employed / 365.25 end as years_in_job,
  -a.days_last_phone_change / 365.25 as years_same_phone,
  -a.days_id_publish / 365.25 as years_same_id,
  -a.days_registration / 365.25 as years_registered,
  (a.flag_own_realty = 'Y')::int as owns_home, (a.flag_own_car = 'Y')::int as owns_car, a.own_car_age as car_age,
  (a.reg_city_not_work_city)::int as works_elsewhere, (a.reg_city_not_live_city)::int as lives_elsewhere,
  -- questions that others asked about them
  a.amt_req_credit_bureau_year as enquiries_year, a.amt_req_credit_bureau_qrt as enquiries_quarter, a.amt_req_credit_bureau_mon as enquiries_month,
  a.flag_document_3 as document_3,
  -- who somebody is, and not what they do. Notebook 3 decides about these
  a.name_education_type as q_education, a.occupation_type as q_occupation, a.organization_type as q_employer, a.name_housing_type as q_housing,
  a.region_rating_client_w_city as q_region_rating, a.region_population_relative as q_region_people,
  a.def_30_cnt_social_circle as q_late_friends, a.obs_30_cnt_social_circle as q_friends,
  (a.days_employed = 365243)::int as q_no_job, a.flag_work_phone as q_work_phone,
  -- what the lender has seen of them before
  p.* exclude (sk_id_curr, asked_last_year, largest_loan, usual_instalment),
  a.amt_credit / nullif(p.largest_loan, 0) as credit_to_largest,
  a.amt_annuity / nullif(p.usual_instalment, 0) as instalment_to_usual,
  p.asked_last_year / a.amt_income_total as asked_to_income
from applications a left join past p using (sk_id_curr)
order by id;
