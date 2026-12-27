# Compliance: which rule is kept where

I'm a student and not a lawyer. This page shows how I read the rules on **27 December 2026**, and which line of code keeps each of them. A lender would have it checked by its own lawyers, for its own country.

## The rules, and the code that keeps them

| What is asked for | Where it comes from | What this project does | Where it is tested |
|---|---|---|---|
| Nobody is treated differently because of race, colour, religion, national origin, sex, marital status or age | US Equal Credit Opportunity Act, Regulation B | Gender, age, family and children are never an input. Race, colour, religion and nationality aren't in the data. The web service refuses a request that brings one of them | `evals.py`, first line; `test_nothing_protected_goes_in`; `test_the_web_service_does_not_want_to_know` |
| Age may only be used in a sound statistical system, and nobody of 62 or older may be worse off because of it | [Regulation B, § 1002.6](https://www.consumerfinance.gov/rules-policy/regulations/1002/6/) | The age isn't used for a decision at all. People of 62 and over are a group of their own in every test | `reports/groups.csv` |
| A refused person learns the main reasons, and specific ones | Regulation B, § 1002.9 | Up to four topics with the largest SHAP values against the usual approved customer. "Your score was too low" can't appear | `explain.Letter`; two evals; `test_every_refusal_has_reasons_and_none_is_protected` |
| The reasons are the real ones | the same | If the named topics are set to usual answers, most of the refused would get a yes. With topics drawn by luck far fewer would | `explain.without_reasons`; an eval |
| Harmless questions mustn't be a mask for forbidden ones | good practice | `proxies` measures how well each answer guesses gender and age. Job, employer, schooling, address and friends are left out completely | notebook 3; `reports/proxies.csv` |
| No group is approved less than four fifths as often as others | a rule of thumb from American employment guidelines | A term in the training closes the gap between the under 30s and everybody else, and the evals stop the release if it opens again. Read more strictly, against the one group that is approved most often, it isn't reached for the young. See below | `fair.py`; four evals |
| The threshold is the same for everybody | equal treatment | The cut follows from the price of the loan. There is no cut of its own for any group of people, although that would repair many a fairness table within a minute | `threshold.py`; `desk.limit` |
| Equal customers get equal chances | equal opportunity (Hardt, Price and Srebro, 2016) | The approval rate among those who would have paid, for every group | an eval; notebook 5 |
| A model is documented, tested, and watched | US guidance on model risk, SR 26-2 | [Model card](MODEL_CARD.md), evals before each release, a rule to beat, alarms, and a way back to the scorecard | `evals.py`, `monitor.py`, the checks on GitHub |
| A person can step in, and every decision leaves a trace | EU AI Act, credit scoring is a high-risk use | Where the forests disagree a person decides. Each answer of the service carries the version, the fingerprints of model and input, and the time | `desk.py`, `api.py` |

## What has changed lately

* **United States, 21 July 2026.** The [final rule on Regulation B](https://www.federalregister.gov/documents/2026/04/22/2026-07804/equal-credit-opportunity-act-regulation-b) took the effects test (disparate impact) out of the regulation. Treating people differently on purpose stays forbidden, and so do vague reasons. The rule is being fought over in court. I keep testing for effects, because a rule can come back, other countries and some states still have it, and because I'd like to know.
* **United States, 17 April 2026.** The [revised guidance on model risk](https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm) (SR 26-2) has replaced SR 11-7 from 2011.
* **European Union.** Whoever scores people for credit runs a high-risk system under Annex III of the [AI Act](https://artificialintelligenceact.eu/annex/3/). Regulation (EU) 2026/1744 has [moved the date](https://www.whitecase.com/insight-alert/eu-ai-omnibus-enters-force-amending-ai-act) from which the duties apply to 2 December 2027.
* **India.** The Reserve Bank's [FREE-AI report](https://rbi.org.in/Scripts/PublicationReportDetails.aspx?ID=1306) of August 2025 recommends fairness, reasons and a human in charge. It is a recommendation and not a law, and guidance on model risk was still a draft when I last looked.

## The uncomfortable part

**The fairness term needs the age while it learns.** The model has to be told whom it treats badly, or it can't stop. At the door nobody is asked for it. Whether even that is allowed is a question on which lawyers disagree, and it is the first thing I'd ask them. With `MU = (0,)` in `settings.py` the term is switched off, and `reports/price_of_fairness.csv` says what then happens to the young.

**Four fifths of whom?** I compare people under 30 with everybody else. The original rule of thumb compares each group with the one that does best, and that is the people of 62 and over. Against them the young stay below four fifths (`reports/groups.csv`). A stronger term would close this gap too, and with it XGBoost would rank no better than the old scorecard. I stopped before that point, and somebody else should be able to see where I stopped.

**The first version failed.** The strength of the term had been chosen at 85% approvals, the finished desk approves fewer, and the eval stopped it. I moved the choice to where the desk really stands, and left the limit alone.

**Two kinds of fairness can't be had together.** The under 30s really do have difficulties more often. A model that approves them nearly as often as others must promise a little less risk for them than there is. I've chosen the approvals and shown the price (notebook 4a, last table). Somebody else may choose differently, but nobody should do it silently.
