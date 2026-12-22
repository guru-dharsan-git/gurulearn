"""Stop a pipeline when its data has gone bad (use the same lines in a pytest test)."""
import gurulearn as gl
from gurulearn import datasets

df = datasets.load("customer_churn")
gl.check(df, target="churned").raise_if_bad(ignore=["id_column"])
print("Good data passes.")

df["cancellation_reason_code"] = df["churned"].map(lambda v: f"R-{v}")  # known only after the fact
try:
    gl.check(df, target="churned").raise_if_bad()
except gl.DataCheckError as error:
    print(error)
