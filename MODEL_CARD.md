# Model card

**What it does.** For an application for a cash loan it says yes, no, or "a person looks". It gives the chance of payment difficulties, the threshold for this loan, the fair interest, and after a no the main reasons.

**What it is.** A random forest, XGBoost and CatBoost on 58 answers, with a say of 0.1, 0.6 and 0.3, trained on softened labels (fairness term 0.1) and calibrated with a line that may bend. A hazard process with a common factor turns the chance into an intensity. A second one, learnt from 150,000 earlier loans, one for each customer, says when loans end early. Valued together they give each loan its limit. All settings are in `src/credit_intelligence/settings.py` and `reports/options.json`, and how they were found stands in `reports/tuning.csv`.

**What it learnt from.** 184,506 applications (*Home Credit Default Risk*, 2018), with 30,751 more to decide when to stop and 30,751 to calibrate. Default means late by more than a certain number of days with one of the first instalments. It is an early warning and not a final loss.

**How well it does**, on 61,503 applications it had never seen:

| Rule | AUC | Approved | In difficulties among the approved | Defaults caught | Men approved, against women | Under 30s, against others |
|---|---|---|---|---|---|---|
| Scorecard, the rule to beat | 0.759 | 81% | 5.00% | 49.7% | 95% | 72% |
| Scorecard with the same fairness term | 0.749 | 81% | 5.21% | 47.7% | 97% | 85% |
| XGBoost alone | 0.773 | 81% | 4.74% | 52.3% | 94% | 73% |
| Three forests | 0.772 | 81% | 4.79% | 51.9% | 94% | 73% |
| Three fair forests | 0.765 | 81% | 4.89% | 50.9% | 96% | 82% |
| **The desk** | 0.765 | 81% | 4.88% | 50.9% | 96% | 82% |

- **Ranking.** AUC 0.765, KS 0.400, area under the precision-recall curve 0.251 (a guess would have 0.081). XGBoost alone ranks a little better than the three together. Fairness costs about half of the lead over the scorecard.
- **Level.** The calibration error is 0.46%, over ten groups. For single groups of people it is larger, see `reports/calibration_by_age.csv`.
- **Threshold.** A yes up to 12.8% to 13.1%, depending on the loan: there a yes stops paying for itself at the lender's highest interest. The best single cut on the tuning part is 11.5%, and it earns 99.3% of the best value possible on the exam. There is no other cut for any group of people.
- **F2.** The best one is 0.43, if somebody is called risky from a chance of 8.1% on.

**For whom it works how well**, groups with at least 1,000 people in the exam:

| Question | Group | People | In difficulties | Promised | Approved | Approved, among those who paid | Against the best group |
|---|---|---|---|---|---|---|---|
| Gender | Men | 20,980 | 10.4% | 8.6% | 79% | 82% | 96% |
| Gender | Women | 40,523 | 6.9% | 7.8% | 82% | 85% | 100% |
| Age | 30 to 44 | 24,820 | 8.9% | 8.2% | 81% | 84% | 90% |
| Age | 45 to 61 | 22,902 | 6.4% | 7.3% | 85% | 87% | 94% |
| Age | 62 and over | 4,761 | 4.7% | 5.9% | 90% | 91% | 100% |
| Age | Under 30 | 9,020 | 12.0% | 11.0% | 68% | 72% | 76% |
| Family | Living together | 5,966 | 10.2% | 8.8% | 78% | 82% | 92% |
| Family | Married | 39,188 | 7.4% | 7.9% | 82% | 84% | 96% |
| Family | Separated | 4,017 | 7.7% | 7.7% | 83% | 85% | 97% |
| Family | Single | 9,180 | 10.5% | 8.9% | 78% | 81% | 91% |
| Family | Widowed | 3,151 | 5.8% | 7.1% | 85% | 87% | 100% |
| Gender and age | Men, 30 to 44 | 9,484 | 10.3% | 8.3% | 80% | 84% | 89% |
| Gender and age | Men, 45 to 61 | 6,599 | 9.1% | 7.6% | 83% | 86% | 92% |
| Gender and age | Men, under 30 | 3,918 | 13.8% | 11.4% | 66% | 70% | 73% |
| Gender and age | Women, 30 to 44 | 15,336 | 8.0% | 8.1% | 81% | 84% | 90% |
| Gender and age | Women, 45 to 61 | 16,303 | 5.3% | 7.1% | 85% | 87% | 95% |
| Gender and age | Women, 62 and over | 3,782 | 4.3% | 5.8% | 90% | 91% | 100% |
| Gender and age | Women, under 30 | 5,102 | 10.7% | 10.7% | 70% | 74% | 78% |

**What is assumed, since the data doesn't say it.** The difficulties came within twelve months, 60% of what is still owed is lost after a default, the lender's money costs 10% a year, and it doesn't want to charge more than 18%. The length of the new loans is learnt from earlier ones. Notebook 5 changes these assumptions.

**Don't use it for**

- a refusal without a letter, or without the possibility to ask for a person.
- people who aren't like those in the data. Everybody in it had already been given a loan once.
- another country or another year without a new calibration. The data has neither a place nor a date.
- credit cards. For the 10% of revolving loans in the data the price is only a rough one.
- saying why somebody gets into difficulties. The reasons explain the model and not the person.

**Fairness.** Gender, age, family and children are never an input. The age of the people in the training data is used to soften the labels, and nobody is asked for it at the desk. People under 30 are approved 82% as often as everybody else, and gender and family status are far above four fifths. **What it doesn't reach:** against the group that is approved most, which are the people of 62 and over, the under 30s stay at 76%. A lender that reads the four fifths rule that strictly needs a stronger term, and with it XGBoost would rank no better than the scorecard. The price is a promise that is a little too low for the under 30s. More in [COMPLIANCE.md](COMPLIANCE.md).

**When to stop trusting it.** If other people apply than before (PSI above 0.25), if more get into difficulties than promised and an ordinary bad year doesn't explain it, or if early ends leave the band of the clock. Then the scorecard decides until the reason is found.

**Before real use** it needs dates of defaults, the lender's own costs and losses, a lawyer for each country, and the A/B test that is planned in notebook 5 and hasn't been run.
