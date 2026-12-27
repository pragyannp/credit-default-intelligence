# The data

**No row of the original data is in this repository**, only totals, results and pictures. The competition's rules don't allow its data to be passed on, so everybody has to get it at the source.

## Where it comes from

The **Home Credit Default Risk** competition on Kaggle (2018): [kaggle.com/c/home-credit-default-risk](https://www.kaggle.com/c/home-credit-default-risk). An account is free, and the rules have to be accepted once. Two of its files are needed:

| File | What is in it |
|---|---|
| `application_train.csv` (also passed around as `application_data.csv`) | 307,511 applications with 122 columns: the loan, the person, the scores of three credit bureaus, and `TARGET`, whether there were payment difficulties |
| `previous_application.csv` | 1,670,214 earlier applications of the same customers, with what became of them, and for many of them the dates |

Put them into `data/raw/`, or leave them where they are and tell the program where that is:

    set CREDIT_RAW=C:\path\to\the\files          (Windows)
    export CREDIT_RAW=/path/to/the/files         (Linux, macOS)

Nothing is copied or imported. DuckDB reads the two files with SQL where they lie, 570 MB in a few seconds, and only the finished table of customers is kept in memory. That's why there is no database server in this project: it would hold a second copy of the same rows and answer no question faster.

## What has to be known about it

| Point | What it means here |
|---|---|
| `TARGET` = 1 | Late by more than a certain number of days with at least one of the first instalments. This is an early warning, not a final loss. "Default" means exactly this here |
| No date of the default | Only whether it happened. The hazard rate is therefore the same in every month of the window, and the window of twelve months is an assumption (notebook 5 shows 6 and 18) |
| `DAYS_EMPLOYED` = 365243 | "Has no job", for 55,374 pensioners and unemployed people. It is read as unknown |
| Income | The file doesn't say for which period. The instalment is monthly, and an income that is six times as large only makes sense if it is monthly too. The model uses the ratio and doesn't mind |
| The length of the new loans | Isn't in the file. It is learnt from the earlier cash loans, where amount, instalment and length are all known |
| `SK_ID_CURR` | Only links the two files. It is never an input |
| Race, colour, religion | Aren't in the file. Good, and also a pity: nobody can test for them |
| Only those who got a loan | People who were refused have no outcome. See notebook 3 |
| Currency and country | Not told. All amounts are in the unknown currency of the file |
