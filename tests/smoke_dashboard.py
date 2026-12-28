from streamlit.testing.v1 import AppTest
at = AppTest.from_file("../app.py", default_timeout=120).run()
assert not at.exception, at.exception
print("overview ok")
[b for b in at.button if "intrusion" in b.label][0].click().run()
assert not at.exception, at.exception
print("demo ok", [s.value for s in at.success])
for p in ["Detection + Investigation","Response Center"]:
    at.sidebar.radio[0].set_value(p).run()
    assert not at.exception, (p, at.exception)
    print(p,"ok")
# approve flow in manual mode
btn=[b for b in at.button if b.label=="Approve"]
print("approve buttons", len(btn))
at.session_state["mode"]="autonomous"
# live monitor ticks
at.sidebar.radio[0].set_value("Overview + Live Monitor").run()
[b for b in at.sidebar.button if "Reset" in b.label][0].click().run()
at.session_state["running"] = True
for _ in range(12):
    at.run()
assert not at.exception, at.exception
print("live ok; buffer rows:", len(at.session_state["buffer"]))
