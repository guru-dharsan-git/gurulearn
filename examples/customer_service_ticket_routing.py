"""Customer service: send each ticket to the right team automatically."""
import gurulearn as gl
from gurulearn import datasets

df = datasets.load("support_tickets")

router = gl.TextClassifier().fit(df, target="category", text="message")
print(router.predict(["I forgot my password", "my order has not arrived yet"]))
router.save("ticket_router.joblib")
# Later / elsewhere:  gl.load("ticket_router.joblib").predict([...])
