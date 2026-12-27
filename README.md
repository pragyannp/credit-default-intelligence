# Credit default intelligence

**Who will default, and why the model thinks so?**

Two people ask for the same loan on the same morning. One in twelve such people will get into difficulties with the first instalments, and nobody can see from their faces who it is. Say yes to everybody and the honest ones pay for the others. Say no too often and you send away the very people who needed you. And whoever hears a no has a right to know why.

So this project builds a lending desk that has to answer three questions before it may open its mouth: **how likely** is it that this goes wrong, **when**, and **why does it think so**? For the first, a **random forest**, **XGBoost** and **CatBoost** vote, and a calibrated line turns their vote into a probability that keeps its promise. For the second, two **hazard processes** run like clocks beside every loan, one for a default and one for an early end, and give the risk its price. For the third there are **SHAP values**, **partial dependence** and **permutation importance**. **Fairness** isn't a paragraph at the end: it sits inside the training, and an eval stops the release if it slips.

It learns from 307,511 real applications and 1.67 million earlier ones, and a fifth of the applicants, whom it has never met while learning, are the exam.

![From 58 answers to one decision](reports/figures/12_structure.png)

*In a hurry? Read [what the forests add](#what-the-forests-add), then [the model in production](#the-model-in-production). The equations are happy to wait for a rainy Sunday.*

## What the forests add

All rules say yes to the same share of the 61,503 people in the exam, so that nobody wins by being strict.

| Rule | AUC | Approved | In difficulties among the approved | Defaults caught | Under 30s approved, against others |
|---|---|---|---|---|---|
| Everybody gets a yes | 0.500 | 100% | 8.07% | 0.0% | 100% |
| Scorecard (logistic regression), the rule to beat | 0.759 | 81% | 5.00% | 49.7% | 72% |
| The same scorecard, made equally fair | 0.749 | 81% | 5.21% | 47.7% | 85% |
| Random forest alone | 0.757 | 81% | 4.97% | 50.1% | 73% |
| XGBoost alone | 0.773 | 81% | 4.74% | 52.3% | 73% |
| CatBoost alone | 0.770 | 81% | 4.84% | 51.4% | 74% |
| Three forests, one voice | 0.772 | 81% | 4.79% | 51.9% | 73% |
| The same, with the fairness term | 0.765 | 81% | 4.89% | 50.9% | 82% |
| **The desk: fair forests and two clocks** | 0.765 | 81% | 4.88% | 50.9% | 82% |

"Default" means payment difficulties with the first instalments. A coin has an AUC of 0.5.

![At every strictness the forests let in fewer bad loans](reports/figures/34_strategy.png)

What I take home from this table, the uncomfortable parts included:

- **The forests beat the scorecard, and being fair costs them about half of that lead.** Without the fairness term they catch 2.1 points more of the defaults at the same number of approvals, and with it 1.2 (95% range 0.2 to 2.1).
- **But the usual scorecard isn't a fair opponent, in both senses.** It approves people under 30 only 72% as often as others. Against a scorecard with the same fairness term, the forests catch 3.3 points more (2.4 to 4.1).
- **Three forests don't rank better than XGBoost alone, but even a hair worse** (AUC -0.0012, range -0.0020 to -0.0004). I keep the choir for another reason: where the three disagree, the honest answer is "I don't know", and a person takes a look. That happens for 8.0% of the applications.
- **The data has a ceiling.** Most of what can be known stands in three credit bureau scores. Without them the AUC falls from 0.773 to 0.725. If somebody shows you 0.95 on this data, ask to see their SMOTE.

## The model in equations

**One forest after the other.** The random forest grows its trees side by side and takes their mean. The two boosted ones grow them one after the other, each correcting what the sum so far got wrong.

```math
f_{\mathrm{RF}}(x)=\frac1B\sum_{b=1}^BT_b(x),\qquad f^{(m)}(x)=f^{(m-1)}(x)+\eta\,T_m(x),\quad T_m=\arg\min_T\sum_i\Big(g_iT(x_i)+\tfrac12h_iT(x_i)^2\Big)+\Omega(T)
```

**One voice.** Each score is put on the same scale, and the tuning part decides how much it counts. All 66 mixtures in steps of a tenth were tried ([`reports/voices.csv`](reports/voices.csv)). Every forest keeps at least a tenth, because a second opinion that nobody hears isn't one.

```math
z(x)=\sum_jv_j\,\frac{f_j(x)-\bar f_j}{\sigma_j},\qquad v=(0.1,\ 0.6,\ 0.3)
```

**From a voice to a promise: calibration.** A score only sorts people. To give a loan its price, 7% has to mean that 7 in 100 really get into difficulties. The line that translates may bend, and it never turns around.

```math
\Pr(\text{default}\mid x)=\sigma\Big(\beta_0+\sum_k\beta_k\,(z-\kappa_k)_+\Big),\qquad \text{never decreasing in }z
```

**Fairness inside the training.** A second loss pulls the prediction towards $s$, which is 0 for the group that is approved less often and 1 for everybody else. The idea is from Ravichandran and others (2020). In their paper the printed gradient doesn't belong to the printed loss, so I followed the loss and derived it again, and found something nice on the way: with a softened label $t$ it is the ordinary gradient. Fair boosting is ordinary boosting on labels that have been moved a little, and that's why it works for all three forests.

```math
\mathcal L=\mathrm{CE}(y,p)+\mu\,\mathrm{CE}(s,p),\qquad g_i=(1+\mu)(p_i-t_i),\qquad t_i=\frac{y_i+\mu s_i}{1+\mu}
```

**Two clocks: hazard processes.** Beside every loan runs a clock for the default and one for the early end. Nobody sees the hour in advance, only the intensity $\lambda_t$ with which it tends to ring. If the intensity is right, what has rung minus what was expected is a martingale, a fair game, and this is how the clocks are tested.

```math
\Pr(\tau>t)=\mathbb E\Big[e^{-\int_0^t\lambda_sds}\Big],\qquad M_t=\mathbf 1_{\{\tau\le t\}}-\int_0^{t\wedge\tau}\lambda_s\,ds
```

**A weather for everybody.** Defaults come in waves, since everybody lives in the same economy. So each intensity is multiplied by a common factor $X_t$, a square-root diffusion that likes to come home to 1 (a Cox process). The survival has a closed form. And $\lambda^i$ is solved in such a way that a calibrated 13% stays 13% after twelve months. Good and bad years don't cancel out, and with the plain $-\ln(1-p)$ it would quietly become 12.9%. One of the tests found this, not I.

```math
\lambda^i_t=\lambda^iX_t,\quad dX_t=\kappa(1-X_t)\,dt+\sigma\sqrt{X_t}\,dW_t,\qquad \mathbb E\Big[e^{-\lambda^i\int_0^tX_sds}\Big]=A(t)\,e^{-B(t)}
```

**What the loan is worth.** Month by month the instalment comes, or the whole rest, or only a part of it. The fair rate is the interest at which the lender neither wins nor loses. The desk says yes if it lies below the cap of 18% a year.

```math
V=-C+\sum_{k=1}^nv^kS_{k-1}\Big[(1-d_k)(A+e_kB_k)+d_k(1-\ell)B_{k-1}\Big]
```

Here $C$ is the credit, $A$ the instalment, $B_k$ what is still owed, $S$ the chance that neither clock has rung, $d_k$ and $e_k$ the chances of a default and of an early end in month $k$, and $\ell$ the part that never comes back.

## Were the settings really searched for?

Yes, and `tuning.py` keeps the receipts in [`reports/tuning.csv`](reports/tuning.csv). For every forest a random search draws settings from wide ranges. All of them start on little data, the best third goes on to more, and the last ones see all 184,506 people of the learning part (successive halving). The judge is the log loss on three stratified folds, and never the exam. My own settings by hand had to run in the same race.

| Forest | Settings tried | Models trained | Log loss of my settings by hand | Log loss of the winner | AUC of the winner |
|---|---|---|---|---|---|
| Random forest | 12 | 54 | 0.24840 | 0.24840 | 0.7509 |
| XGBoost | 27 | 120 | 0.24463 | 0.24437 | 0.7650 |
| CatBoost | 18 | 81 | 0.24557 | 0.24549 | 0.7621 |

![The search, round by round](reports/figures/18_tuning.png)

The sober part: the search improved my settings in the fourth digit, and the random forest kept the ones I had. The valley is wide and flat. That is good news, because the result doesn't hang on one lucky setting, and it also means that nobody should promise wonders from tuning.

## Does 7% mean 7%?

The way of calibrating is chosen by cross-validation on the tuning part, and this is how it does on the exam:

| Way | Log loss in cross-validation | Calibration error, exam | Log loss, exam | Brier score, exam |
|---|---|---|---|---|
| Nothing, the raw votes |  | 7.23% | 0.27748 | 0.07284 |
| Platt: one straight line | 0.24610 | 1.20% | 0.24601 | 0.06776 |
| Isotonic: steps | 0.24530 | 0.27% | 0.24537 | 0.06763 |
| **A line that may bend (used)** | 0.24466 | 0.46% | 0.24433 | 0.06744 |

![What was promised, and what came](reports/figures/20_calibration.png)

Left alone, the votes promise 15.3% on average, and 8.1% come. The bent line has the best log loss in cross-validation, and so it was chosen before the exam had a say. On the exam the steps are a little closer, which is luck I'm not allowed to use. For the under 30s the promise is a bit too friendly, and that's the price of the fairness term (notebook 4a, last table).

## Where does a yes become a no?

This is the second calibration, and the one that is easily forgotten. A true probability doesn't decide anything yet. For that one needs a **threshold**, and most libraries quietly take one half. The better question is what each mistake costs. If a loan brings $G$ when all goes well and costs $L$ when it doesn't, a yes is worth it up to $p^*$:

```math
(1-p)\,G-p\,L\ge0\quad\Longleftrightarrow\quad p\le p^*=\frac{G}{G+L}
```

At the highest interest this lender wants to ask for, a good loan brings 6.5 per 100 lent and a bad one costs 43.1. So the threshold isn't a taste, it follows from the price, as long as the probabilities are true. To check it, `threshold.py` tries every cut from 1% to 60% on the tuning part with what really happened there, chooses the best one, and shows each candidate to the exam once.

| Threshold | Cut | Approved | Defaults caught | F2 | Value per 100 asked for |
|---|---|---|---|---|---|
| One half, as most libraries do | 50.0% | 99.7% | 2.3% | 0.028 | 4.54 |
| The best F2 | 8.1% | 69.4% | 67.0% | 0.430 | 5.22 |
| Where the two groups lie furthest apart (KS) | 7.4% | 66.4% | 70.3% | 0.430 | 5.11 |
| $p^*$ of the average loan | 16.0% | 85.0% | 44.3% | 0.378 | 5.44 |
| **Highest value on the tuning part** | 11.5% | 78.6% | 54.9% | 0.413 | 5.43 |
| **$p^*$ of each loan (the desk)** | own | 81.1% | 50.9% | 0.402 | 5.47 |

![The hill of all thresholds](reports/figures/20b_threshold.png)

The best cut on the tuning part is **11.5%**. Drawn again and again from the same people it lies between 10.5% and 13.5%, so nobody should fight for its second digit. On the exam it earns 99.3% of what the best cut possible there would have earned. One half says yes to 99.7%, and the best F2 sends away 31% of the people, because it has never heard of money. All of this hangs on the calibration: with the raw votes the same rule would approve only 47% and earn 3.98 instead of 5.47.

![At the border a loan is worth nothing](reports/figures/20c_border.png)

And here is the test of the threshold itself. At the border a loan should be worth nothing. Loans just inside earned +1.14 per 100 (0.38 to 1.90), and those just outside -0.05 (-0.98 to 0.88), so the border stands where it should. I had expected every loan to have a limit of its own. They hardly differ: nine in ten lie between 12.8% and 13.1%, and a limit for every loan earns only 0.03 per 100 more than the one good cut (0.01 to 0.06). Their real virtue is that they move by themselves when the lender changes its price.

## Results

All of them come from the exam, unless a row says otherwise.

| Question | Result | Where |
|---|---|---|
| What does the desk say? | Yes to 77% (of whom 4.6% get into difficulties), no to 15% (23.7%), and 8% go to a person (12.8%) | notebook 5 |
| What is the fair interest? | 12.6% a year for the loan in the middle, before the lender's profit. 36% was asked for | notebook 5 |
| What do early ends cost? | A loan lives 17 months instead of 36, and 100 lent are worth 18 instead of 29 at the interest that was asked for | notebook 5 |
| Did the clock of the early ends get it right? | 83.3 of interest came per 100 that were planned, and it had said 83.1 (customers of the exam) | notebook 4c |
| How many more people could hear a yes at today's risk? | +1.2 points with the fair forests, +1.9 without the fairness term | notebook 4a |
| How many sentences are enough? | 6 short rules reach 75% of what the forests are worth | notebook 4b |
| What if my assumptions are wrong? | A loss of 80% instead of 60% approves 75%, a loss of 40% 89%. A cap of 24% approves 92% | notebook 5 |

## Rare defaults: stratifying helps, SMOTE doesn't

Only one applicant in twelve gets into difficulties. Every split and every fold is **stratified**, so that each part has the same share of them. **SMOTE** goes further and invents new defaults between the real ones. I tried it properly, inside the training only, and judged it on real people:

| XGBoost, learning from | AUC | Best F2 | Calibration error |
|---|---|---|---|
| The data as it is (used) | 0.771 | 0.437 | 0.4% |
| More weight for the defaults | 0.771 | 0.437 | 31.8% |
| Some good ones left out | 0.769 | 0.431 | 33.0% |
| SMOTE, inside the training | 0.680 | 0.369 | 15.4% |

Weights and leaving people out move the probabilities and hardly the order, so a different cut does the same without spoiling the calibration. SMOTE invents people with half a car.

And here is a trap that explains many wonderful numbers on the internet. If one invents the defaults **before** splitting the data, the exam is full of cousins of what the model has just learnt. The report then says an F2 of 0.91. The same model on real customers has 0.11. The best honest F2 I can get is 0.44, and it comes from moving the cut, with nobody invented.

## The model in production

A model that decides about people has more to prove than a good score. Which rule is kept by which line of code stands in [COMPLIANCE.md](COMPLIANCE.md), with the sources.

**Fairness and the law come first.** Gender, age, family and children are never an input, and the web service refuses a request that brings one of them. But leaving a column out isn't enough, because the other answers remember it: together they guess "under 30" with an AUC of 0.94. Even worse, dropping the age made the young **worse** off, from 78% of the approvals of others to 72%. The model no longer knew that a short time in the job is normal at 23. The fairness term brings them back over four fifths, and it costs 0.008 of AUC and 1.0 points of the defaults caught.

![Does everybody get the same chance?](reports/figures/35_groups.png)

**Reasons for every no.** The strongest topics against the usual approved customer go into the letter, in words and never as "your score was too low". They are the real reasons: with the named ones set to usual answers, 100% of the refused would have got a yes, and with as many topics drawn by luck only 47%.

![Why this customer got a no](reports/figures/27_letter.png)

**Evals, before every release.** A failure has a consequence.

| Eval | Result | Has to be | Passed | If not |
|---|---|---|---|---|
| Protected answers among the inputs | 0 | none | yes | no release, and nobody may overrule it |
| Men are approved as often as women | 96% | at least 80% | yes | no release, and nobody may overrule it |
| The same among those who paid | 97% | at least 80% | yes | no release, and nobody may overrule it |
| People under 30 are approved as often as others | 82% | at least 80% | yes | no release, and nobody may overrule it |
| So is every family status | 91% | at least 80% | yes | no release, and nobody may overrule it |
| Every refusal has a specific reason | 100% | 100% | yes | no release, and nobody may overrule it |
| The reasons add up to the score | gap of 7e-06 | at most 0.001 | yes | a person writes the letters |
| Without the named reasons it would be a yes | 100% | at least 50% | yes | a person writes the letters |
| Catches more defaults than the scorecard | at least 0.2 points | more than 0 | yes | the scorecard stays in use |
| Ranks better than the scorecard | at least 0.003 in AUC | more than 0 | yes | the scorecard stays in use |
| Keeps its promises (calibration error) | 0.46% | at most 1% | yes | the scorecard stays in use |
| The threshold, found without the exam, earns nearly the best value there | 99.3% of it | at least 95% | yes | the scorecard stays in use |
| Leaves few cases to a person | 8.0% | at most 10% | yes | the scorecard stays in use |
| The early-end clock on loans it never saw | 2.1% off | at most 3% | yes | the clock learns again |
| The same clock in the newest half-year | 9.4% off | at most 10% | yes | the clock learns again |

**Four things failed on the way, and I'd rather tell you myself.** The first desk approved the under 30s only 78% as often as others, since I had chosen the strength of the fairness term at another number of approvals than the desk has. The early-end clock didn't know the calendar. And then it expected 5.5% too many early ends, because customers with many earlier loans had spoken many times while it learnt, whereas a new application is one loan. With that put right, the fair forests no longer beat the usual scorecard for certain at the same number of approvals, by a hundredth of a point, and so the tuning part was allowed to choose how much each forest counts. The limits stayed where they were, and the models had to change.

I set the limits when I had already seen the first results. So for this desk they are a description, and only for the next one are they a real exam. The one for the threshold is the exception, since I wrote it down before any threshold was computed. `python -m credit_intelligence evals` reads them from `reports/` within a second, and GitHub does so after every change.

**An A/B test, on real customers.** Scorecard and desk agree about most people, and there is nothing to learn from those. So only the **swap set** is drawn: the people whom one would refuse and the other approve. For them a coin decides whose word counts. In the exam this is 7.4% of the applicants, and with this trick the test needs 2,749 approved loans per group instead of 527,332. **It hasn't been run**, since for that one needs a lender.

```math
n=\frac{\big(z_{0.975}+z_{0.8}\big)^2\,\big(p_A(1-p_A)+p_B(1-p_B)\big)}{(p_A-p_B)^2}
```

**Monitoring.** Two alarms watch the desk (`monitor.py`): PSI for *who* applies, and counted defaults for *what* comes. In a drill, two more defaults in a hundred leave the first one asleep and wake the second (z = 17), so one needs both. And a model really does get old: after an early-end clock had been wound up once and left alone, up to 50% more loans ended than it had expected. One that learns again every half-year stays within 13%.

## Why the model thinks so: the explainable part

**Partial dependence** asks a simple question of the finished model: what if everybody gave this one answer, and changed nothing else? The mean of all those predictions is a curve. The single lines behind it (ICE) show whether the curve is true for everybody or only on average.

```math
\mathrm{PD}_j(v)=\frac1n\sum_{i=1}^n\hat p\big(v,\,x_i^{(-j)}\big)
```

![Nine questions, nine shapes](reports/figures/21_partial_dependence.png)

The bureau scores pull hardest: from the lowest to the highest the average risk falls from 32% to 3%. The length of the loan has a sharp peak at about 13 instalments (12.7%) and then falls to 4.3%. A straight line would have missed that. If the goods cover only 70% of the loan the risk is 11.4%, and if they cover all of it 7.0%. The time in the job, which everybody asks about first, hardly moves anything once the scores are known.

**Two answers at once** turn the curve into a landscape. The contour lines show equal risk, as on a hiking map, the white dotted rings show where people really live, and the thick line is the border between yes and no.

![A map of the risk](reports/figures/23_risk_map.png)

Do two answers do more together than each on its own? Friedman's $H$ measures it: 0.22 for goods and length, 0.10 for scores and length, and only 0.02 for scores and the job (0 is a plain sum, 1 is nothing but interplay).

Two answers that hang together can fool a partial dependence plot, since it also asks about people who don't exist. So **accumulated local effects** check the same curves, and they tell the same story.

**Permutation importance** shuffles an answer and looks at what the ranking loses. Because related answers cover for each other, I shuffle whole topics too.

![What the model would lose](reports/figures/25_topics.png)

**SHAP values** split one single prediction among its answers, fairly in the sense of a cooperative game, and they add up to the score exactly.

```math
\hat f(x)=\phi_0+\sum_j\phi_j,\qquad \phi_j=\sum_{A\subseteq F\setminus j}\frac{|A|!\,(|F|-|A|-1)!}{|F|!}\big(\hat f(A\cup j)-\hat f(A)\big)
```

![What pushes people towards a no](reports/figures/26_shap.png)

**A few sentences that one can say out loud.** Nobody can recite three forests. So I also went the other way, with the *logical analysis of data* (Boros, Hammer and others, 2000), which Kar Gangopadhyay, Sheth and Chauhan (2023) use to find fraud. It turns every answer into yes-or-no questions, builds all combinations of up to three of them, and keeps the few that together cover the most. Fraud patterns can be nearly pure, and here they can't: people with the same answers end differently. So I let a pattern stay if the people whom it adds are riskier than the threshold of the desk.

```math
\text{no, if}\quad P_1\vee P_2\vee\dots\vee P_m,\qquad P=\bigwedge_{j\in S}\ell_j,\quad|S|\le3
```

| No, if all of this is true | People in the exam | In difficulties | Caught so far |
|---|---|---|---|
| Mean bureau score below 0.30 | 6,074 | 23.2% | 28.4% |
| Mean bureau score below 0.38, time in the job below 10.0 years, part of the loan covered by the goods below 87% | 4,144 | 23.8% | 35.4% |
| Mean bureau score below 0.38, lowest bureau score below 0.22, third bureau's score below 0.41 | 4,570 | 23.3% | 39.1% |
| Mean bureau score below 0.38, lowest bureau score below 0.22, time in the job below 5.9 years | 5,277 | 23.4% | 40.3% |
| Highest bureau score below 0.40, time in the job below 4.5 years | 3,268 | 25.6% | 41.7% |
| Highest bureau score below 0.51, part of the loan covered by the goods below 87%, time in the job below 3.4 years | 2,290 | 24.9% | 42.9% |

Out of 2,020 patterns these 6 were enough. They refuse 17.1% of the people and catch 42.9% of the defaults. With as many refusals the forests catch 48.2%, so in all the sentences are worth 75% of the forests. That's a lot for something one can learn by heart! But I don't let them decide, for two reasons. They know nothing of the fairness term, and the under 30s would hear yes only 72% as often as others. And I had hoped that they'd help where the forests disagree, and they don't: if a sentence fits, 12% get into difficulties there, and if none fits 13%.

## Ideas from papers, and what they did here

A good paper is a promise about somebody else's data. So each idea had to prove itself on the tuning part.

| Idea | From | What happened here | Used |
|---|---|---|---|
| Fairness as a second loss inside boosting | Ravichandran and others (2020) | The under 30s hear yes 82% as often as others instead of 73% | yes |
| Choose the cut by money and not by accuracy | Elkan (2001), Verbraken and others (2014) | +0.21 per 100 asked for, against the cut with the best F2 | yes |
| Short logical patterns | Boros, Hammer and others (2000), Kar Gangopadhyay and others (2023) | 6 sentences reach 75% of what the forests are worth | beside the forests |
| Let the data choose how much each forest counts | ensembles in credit scoring, Lessmann and others (2015) | Log loss 0.24466 instead of 0.24501 with my first guess | yes |
| Ask how the 500 most similar customers paid | well known from competitions | AUC -0.0009, and a reason that nobody would like to read in a letter | no |
| SMOTE | Chawla and others (2002) | AUC -0.092 for XGBoost | no |

The last two can be repeated with `python scripts/ask_the_neighbours.py` and `python -m credit_intelligence help`.

## Everybody has bad years together

The mean is a comfortable number, and nobody has ever lived in it. I let 4,000 possible years pass over the approved loans, each with a weather of its own. The usual year loses 2.9 of 100 lent, one in a hundred loses 5.9, and one in a thousand 7.4. If everybody's luck were only their own, that last one would be 3.1. How rough the weather can get isn't in the data, so it follows the Basel formula for consumer loans.

![Bad years](reports/figures/31_bad_years.png)

## The project in eight notebooks

They are saved with their output and can be read here without running anything. Every equation stands where it is used.

| Stage | The question | What it contains |
|---|---|---|
| [1 Frame the decision](notebooks/1_frame_the_decision.ipynb) | What is really being decided? | Checks of the data, who asks, what a yes and a no can cost |
| [2a Explore the data](notebooks/2a_explore_the_data.ipynb) | Who gets into difficulties? | The EDA: gaps, outliers, people who have been employed for 1,000 years, one answer at a time and two together, 1.67 million earlier applications |
| [2b Write the structure](notebooks/2b_write_the_structure.ipynb) | How do 58 answers become one decision? | The three forests, the two clocks, the weather, the value of a loan |
| [3 Identify the effect](notebooks/3_identify_the_effect.ipynb) | What can this data really tell us? | What the bureau scores are worth, hidden proxies, the fairness term, SMOTE and its trap, those who were refused |
| [4a Search, learn and calibrate](notebooks/4a_search_learn_and_calibrate.ipynb) | Were the settings searched for, does 7% mean 7%, and where does a yes end? | Successive halving, four ways to calibrate, the calibration of the threshold, the exam |
| [4b Why the model thinks so](notebooks/4b_why_the_model_thinks_so.ipynb) | What has it learnt? | Partial dependence, the risk map, ICE, ALE, permutation, SHAP, the letters, rules that one can say out loud |
| [4c Run it forward in time](notebooks/4c_run_it_forward_in_time.ipynb) | When does it happen? | Nelson-Aalen, the martingale test, the interest that really came, 4,000 possible years |
| [5 Decide, sign and keep watching](notebooks/5_decide_and_watch.ipynb) | What should the lender do, and when should it stop listening? | The desk, wrong assumptions, the same chance for everybody, evals, the plan of the A/B test, alarms, and a [memo](reports/memo.md) |

## How it is built

```mermaid
flowchart TD
  A[307,511 applications<br>1.67 m earlier ones] -->|SQL, DuckDB| B[58 answers<br>nothing protected]
  B --> S[Search<br>successive halving]
  S --> C[Random forest]
  S --> D[XGBoost]
  S --> E[CatBoost]
  C --> F[One voice<br>calibrated]
  D --> F
  E --> F
  F --> G[Default clock<br>and its weather]
  A -->|150,000 loan lives<br>one for each customer| H[Early-end clock]
  G --> I[Price and limit<br>of the loan]
  H --> I
  I --> J[Yes, no, or<br>a person looks]
  J --> K[SHAP<br>the letter]
  J --> L[Evals] --> M[FastAPI]
  M --> N[Alarms]
  N -->|learn again| S
```

| Where | What |
|---|---|
| `sql/` | Checks, the applicants, their earlier loans, the lives of the loans |
| `src/credit_intelligence/` | `features`, `forests`, `tuning`, `calibration`, `threshold`, `imbalance`, `fair`, `hazard`, `value`, `desk`, `explain`, `patterns`, `monitor`, `ab_test`, `evals`, `api` |
| `tests/` | 50 tests on an invented lender whose risks are known, so that no download is needed |

There is no database server. DuckDB reads the two CSV files with SQL where they lie, and a server would only hold a second copy of the same rows.

## Run it

Python 3.11 or newer. How to get the data stands in [data/README.md](data/README.md).

```bash
pip install -r requirements.txt && pip install --no-deps -e .
pip install pytest httpx && pytest                    # works without the data

export CREDIT_RAW=/folder/with/the/two/files          # they are read there and never copied
python -m credit_intelligence all                     # about an hour on a laptop with 8 cores, half of it for the search
python -m credit_intelligence serve                   # http://127.0.0.1:8000/docs
```

Then ask it about somebody. Every answer that isn't known may be left out:

```bash
curl -X POST http://127.0.0.1:8000/decide -H 'Content-Type: application/json' \
  -d '{"credit": 640000, "instalment": 31000, "income": 150000, "goods_price": 500000, "score_2": 0.34, "score_3": 0.28, "years_in_job": 1.5,
       "other": {"refused_share": 0.4}}'
```

```json
{
  "verdict": "no",
  "chance of payment difficulties": 0.2743,
  "highest chance this loan can carry": 0.1297,
  "each forest": {
    "Random forest": 0.2532,
    "XGBoost": 0.2534,
    "CatBoost": 0.3111
  },
  "fair rate per year": 0.2905,
  "rate asked for per year": 0.4056,
  "clocks": {
    "months planned": 36,
    "still paying as planned, after 12 months": 0.401,
    "months the loan will probably last": 13.0
  },
  "reasons": [
    {
      "reason": "Your credit bureau scores",
      "weight": 1.513
    },
    {
      "reason": "How little of the loan is covered by the goods",
      "weight": 0.308
    },
    {
      "reason": "Earlier refusals",
      "weight": 0.228
    },
    {
      "reason": "The size and the length of the loan",
      "weight": 0.171
    }
  ],
  "what counted against": [
    "Your credit bureau scores",
    "How little of the loan is covered by the goods",
    "Earlier refusals",
    "The size and the length of the loan"
  ],
  "record": {
    "version": "1.0.0",
    "model": "f26936c06ff67556",
    "input": "40de7943549598f1",
    "at": "2026-12-27T11:37:50Z"
  }
}
```

There is a `Dockerfile` too, with the commands at its top.

## What is still concealed

The model knows who, a little about when, and much less about why than its title promises. These are the questions I couldn't answer.

- **The day of the default.** The data only says that difficulties came within the first instalments, and not when. So the default clock ticks evenly, and its window of twelve months is my assumption. The early-end clock has real dates.
- **Those who were refused.** Nobody knows how they would have paid. The model only knows people whom somebody has already trusted once.
- **Whether a reason is a cause.** SHAP says what moved the model, and not what would move a life. "Few enquiries at the bureau" isn't advice.
- **What a default costs.** I take 60% of what is still owed, and notebook 5 changes that. The lender would know better.
- **Race, colour and religion.** They aren't in the data. That's good, and it also means that nobody can test for them.
- **How honest my exam still is.** While I was building this I looked at it several times, for the choice of the answers, a first guess for the votes and the size of the random forest, and again whenever an eval failed. The search, the final votes, the calibration and the threshold never saw it. A truly fresh exam would be next year's customers, preferably over a coffee :)

## Credits

Data: *Home Credit Default Risk*, Kaggle (2018), used under the rules of the competition. No row of it is in this repository. This project isn't connected with the publisher. Typeface: Archivo, SIL Open Font License. Edits assisted by AI.

**References.** Breiman, *Random forests* (2001). Friedman, *Greedy function approximation: a gradient boosting machine* (2001). Chen and Guestrin, *XGBoost* (2016). Prokhorenkova and others, *CatBoost: unbiased boosting with categorical features* (2018). Ravichandran, Khurana, Venkatesh and Edakunni, *FairXGBoost: fairness-aware classification in XGBoost* (2020). Jamieson and Talwalkar, *Non-stochastic best arm identification and hyperparameter optimization* (2016). Bergstra and Bengio, *Random search for hyper-parameter optimization* (2012). Platt, *Probabilistic outputs for support vector machines* (1999). Zadrozny and Elkan, *Transforming classifier scores into accurate multiclass probability estimates* (2002). Chawla and others, *SMOTE* (2002). Elkan, *The foundations of cost-sensitive learning* (2001). Verbraken, Bravo, Weber and Baesens, *Development and application of consumer credit scoring models using profit-based classification measures* (2014). Lessmann, Baesens, Seow and Thomas, *Benchmarking state-of-the-art classification algorithms for credit scoring* (2015). Friedman and Popescu, *Predictive learning via rule ensembles* (2008). Boros, Hammer, Ibaraki, Kogan, Mayoraz and Muchnik, *An implementation of logical analysis of data* (2000). Hammer, Kogan and Lejeune, *A logical analysis of banks' financial strength ratings* (2012). Kar Gangopadhyay, Sheth and Chauhan, *LAD in finance: accounting analytics and fraud detection* (2023). Lundberg and others, *From local explanations to global understanding with explainable AI for trees* (2020). Apley and Zhu, *Visualizing the effects of predictor variables in black box supervised learning models* (2020). Hardt, Price and Srebro, *Equality of opportunity in supervised learning* (2016). Bielecki and Rutkowski, *Credit risk: modeling, valuation and hedging* (2002). Lando, *On Cox processes and credit risky securities* (1998). Cox, Ingersoll and Ross, *A theory of the term structure of interest rates* (1985). Aalen, *Nonparametric inference for a family of counting processes* (1978). Vasicek, *The distribution of loan portfolio value* (2002). Marx, Calmon and Ustun, *Predictive multiplicity in classification* (2020).
