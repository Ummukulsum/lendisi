# ============================================================
# ui/steps.py — clickable step bar for the applicant screens
#
#   ✓ ROLE   ✓ PROFILE   3 RESULT   4 RECOURSE   5 ADVISOR
#
# Profile, Result, Recourse and Advisor are links. Result, Recourse
# and Advisor only work once an application has been assessed (the
# router in app.py would send the user back to the form otherwise).
# Role is a label only, so nobody leaves their application by accident;
# "Start over" in the header does that on purpose.
# ============================================================

import streamlit as st

STEPS = [
    # (id, label, screen it opens)
    ("role", "Role", None),
    ("profile", "Profile", "form"),
    ("result", "Result", "result"),
    ("recourse", "Recourse", "recourse"),
    ("advisor", "Advisor", "chat"),
]


def step_nav(current: str, go_to) -> None:
    ids = [s[0] for s in STEPS]
    current_i = ids.index(current)
    assessed = st.session_state.get("prediction") is not None

    kind = st.session_state.get("app_kind")
    with st.container(key="ln_steps", horizontal=True, gap="medium"):
        for i, (sid, label, screen) in enumerate(STEPS):
            # Business and car applications show result and paths on one screen
            if kind in ("msme", "car") and screen in ("result", "recourse"):
                screen = f"{kind}_result"
            active = i == current_i
            text = f"✓ {label}" if i < current_i else f"{i + 1} {label}"
            reachable = (screen is not None and not active
                         and (screen == "form" or assessed))
            key = f"step_{sid}_active" if active else f"step_{sid}"
            clicked = st.button(text, key=key, type="tertiary",
                                disabled=not (reachable or active),
                                help=None if active or not reachable else f"Go to {label.lower()}")
            if clicked and reachable:
                go_to(screen)
