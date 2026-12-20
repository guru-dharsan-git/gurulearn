"""Healthcare: route free-text triage notes to the right department."""
import gurulearn as gl
from gurulearn import datasets

df = datasets.load("clinical_notes")

clf = gl.TextClassifier().fit(df, target="department", text="note")
print(clf.predict(["sudden chest pain and short of breath", "itchy rash after new soap"]))
print(clf.top_words(5))                      # words that signal each department
