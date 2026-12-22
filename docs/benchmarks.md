# Benchmarks

Every number here comes from a script in [`benchmarks/`](https://github.com/guru-dharsan-git/gurulearn/tree/main/benchmarks) that you can run yourself.

## Does the Data Doctor find real problems?

[`data_doctor.py`](https://github.com/guru-dharsan-git/gurulearn/blob/main/benchmarks/data_doctor.py) takes four real scikit-learn tables (breast cancer, wine, iris, diabetes) and plants one known problem at a time. A problem counts as found only when the right check names the right column.

| Planted problem | Found |
|---|---|
| a column that contains the answer | 4 of 4 |
| an ID column | 4 of 4 |
| numbers stored as text | 4 of 4 |
| `?` used for missing values | 4 of 4 |
| -999 used for missing values | 4 of 4 |
| one category spelled two ways | 4 of 4 |
| a constant column | 4 of 4 |
| an almost empty column | 4 of 4 |
| duplicated rows | 4 of 4 |
| same row, different answers | 4 of 4 |
| training rows repeated in the test set | 4 of 4 |
| a shifted column in the test set | 4 of 4 |
| **All** | **48 of 48** |

On the untouched tables the only warning was that wine and iris are small (under 200 rows), which is true.

These are typical, clear-cut cases, chosen by the authors of the check. Subtle problems, such as a leak spread over several columns, can still be missed.

<!-- tabular -->
