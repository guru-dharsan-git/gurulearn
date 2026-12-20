"""Education: predict final exam scores and see what helps students most."""
import gurulearn as gl
from gurulearn import datasets

df = datasets.load("student_performance")

model = gl.auto(df, target="final_score")    # picks a regression model automatically
print(model.evaluate())                      # R², MAE, RMSE on held-out students
print(model.explain())                       # study hours? attendance? sleep?
