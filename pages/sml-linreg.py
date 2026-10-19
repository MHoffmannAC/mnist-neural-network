import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

from pages.utils.ml import (
    ROLES,
    generate_ml_data,
    role_scale,
    score_cards,
    select_roles,
    split_players,
    test_size_control,
)
from pages.utils.ui import (
    advanced_mode,
    apply_base_css,
    metric_card,
    page_intro,
    preset_buttons,
    takeaway,
    term,
)

st.set_page_config(layout="wide", page_title="Linear Regression NFL Playground")
apply_base_css("green")

TARGET = "Rec"
MULTI_OPTIONS = ["Targets", "Rush", "Carries", "Games"]

# --- Sidebar ---
st.session_state.setdefault("linreg_slope", 3.0)
st.session_state.setdefault("linreg_intercept", 300.0)
st.session_state.setdefault("linreg_reveal", False)

with st.sidebar:
    st.title("📏 Linear Regression")
    advanced = advanced_mode()
    roles = select_roles(key="linreg_roles", default=ROLES)
    test_size = test_size_control()

    st.subheader("2. Your line")
    slope = st.slider(
        "Slope: extra yards per target",
        0.0,
        12.0,
        step=0.1,
        key="linreg_slope",
        help="How many receiving yards the line adds for every extra target.",
    )
    intercept = st.slider(
        "Intercept: yards at 0 targets",
        -300.0,
        600.0,
        step=10.0,
        key="linreg_intercept",
        help="Where the line crosses the vertical axis.",
    )
    features = ["Targets"]
    if advanced:
        st.subheader("3. More features")
        features = st.multiselect(
            "Features for the multi-feature model",
            MULTI_OPTIONS,
            default=["Targets", "Rush", "Games"],
            help="Games is pure noise: the number of games played says nothing "
            "about a player's receiving yards per season here.",
        )

if not roles:
    st.title("📏 Linear Regression: Predicting Receiving Yards")
    st.warning("Please select at least one role in the sidebar.")
    st.stop()

df = generate_ml_data(tuple(roles), extra_features=True)
train, test, df = split_players(df, test_size)
x_tr, y_tr = train["Targets"].to_numpy(), train[TARGET].to_numpy()

# Least-squares fit on the training players only
ls = LinearRegression().fit(train[["Targets"]], y_tr)
best_slope, best_intercept = float(ls.coef_[0]), float(ls.intercept_)


def line_scores(m, b, data):
    pred = m * data["Targets"].to_numpy() + b
    return mean_absolute_error(data[TARGET], pred), r2_score(data[TARGET], pred)


your_mae, your_r2 = line_scores(slope, intercept, train)
best_mae, best_r2 = line_scores(best_slope, best_intercept, train)
mean_rec = float(y_tr.mean())

# --- Main UI ---
st.title("📏 Linear Regression: Predicting Receiving Yards")
page_intro(
    "The simplest prediction model there is: a **straight line**. Here it predicts a "
    "player's receiving yards from how often the ball was thrown to them (*targets*). "
    "Training means finding the line with the smallest errors. Can you find it by hand "
    "before the computer does?",
    [
        "Move the **slope** and **intercept** sliders until the red error lines get as "
        "short as possible. Watch your MAE.",
        "Click **🤖 Show the computer's line** and compare.",
        "Try **➖ Flat line**: always predicting the average gives an R² of about 0.",
        "Turn on **Advanced mode** and add more features. Does the noise feature "
        "*Games* help?",
    ],
)

st.markdown("**Try this:**")
preset_buttons(
    {
        "➖ Flat line (the average)": {
            "linreg_slope": 0.0,
            "linreg_intercept": float(np.clip(round(mean_rec / 10) * 10, -300, 600)),
            "linreg_reveal": False,
        },
        "📈 Too steep": {
            "linreg_slope": 11.0,
            "linreg_intercept": 0.0,
            "linreg_reveal": False,
        },
        "🤖 Show the computer's line": {"linreg_reveal": True},
    },
)
reveal = st.session_state.linreg_reveal

# --- Scoreboard: you vs. the computer (on the training players) ---
c1, c2, c3, c4 = st.columns(4)
with c1:
    metric_card("Your MAE (yards)", f"{your_mae:.0f}")
with c2:
    metric_card("Your R²", f"{your_r2:.2f}".replace("-0.00", "0.00"))
with c3:
    metric_card(
        "Computer's MAE", f"{best_mae:.0f}" if reveal else "?", "color:#f472b6;"
    )
with c4:
    metric_card("Computer's R²", f"{best_r2:.2f}" if reveal else "?", "color:#f472b6;")
st.caption(
    "Scores on the **training** players. **MAE:** the average miss in yards. "
    "**R²:** the share of the differences between players that the line explains "
    "(1 = perfect, 0 = no better than always guessing the average). Why is R² so "
    "high? In this simulated data, *Targets* is computed from the receiving yards "
    "(yards ÷ ~8 per target, plus noise), so a line fits by construction. Real NFL "
    "data would be messier.",
    help=term("r2"),
)
if reveal and your_mae <= best_mae + 0.5:
    st.success(
        "🏆 Your line is as good as the computer's! You did least squares by eye."
    )

# --- Scatter with the line(s) and residuals ---
x_max = float(df["Targets"].max()) * 1.05
xs = np.array([0.0, x_max])
lines = [
    pd.DataFrame({"Targets": xs, TARGET: slope * xs + intercept, "Line": "Your line"}),
]
if reveal:
    lines.append(
        pd.DataFrame(
            {
                "Targets": xs,
                TARGET: best_slope * xs + best_intercept,
                "Line": "Computer (least squares)",
            },
        ),
    )
lines_df = pd.concat(lines)

res_df = train[["Targets", TARGET]].copy()
res_df["Predicted"] = slope * res_df["Targets"] + intercept

y_scale = alt.Scale(
    domain=[min(-50, float(df[TARGET].min())), float(df[TARGET].max()) * 1.1]
)
x_scale = alt.Scale(domain=[0, x_max])
residual_rules = (
    alt.Chart(res_df)
    .mark_rule(color="#f87171", opacity=0.6)
    .encode(
        x=alt.X("Targets:Q", scale=x_scale),
        y=alt.Y(f"{TARGET}:Q", scale=y_scale),
        y2="Predicted:Q",
    )
)
points = (
    alt.Chart(df)
    .mark_point(size=70, filled=True, opacity=0.9)
    .encode(
        x=alt.X("Targets:Q", scale=x_scale, title="Targets per season"),
        y=alt.Y(f"{TARGET}:Q", scale=y_scale, title="Receiving yards per season"),
        color=alt.Color(
            "True Role:N", scale=role_scale(roles), legend=alt.Legend(orient="right")
        ),
        shape=alt.Shape(
            "Split:N",
            scale=alt.Scale(domain=["Train", "Test"], range=["circle", "triangle-up"]),
            legend=alt.Legend(title="Player set"),
        ),
        tooltip=[
            "True Role",
            "Split",
            "Targets",
            alt.Tooltip(f"{TARGET}:Q", format=".0f"),
        ],
    )
)
line_layer = (
    alt.Chart(lines_df)
    .mark_line(strokeWidth=3)
    .encode(
        x="Targets:Q",
        y=f"{TARGET}:Q",
        strokeDash=alt.StrokeDash(
            "Line:N",
            scale=alt.Scale(
                domain=["Your line", "Computer (least squares)"],
                range=[[1, 0], [6, 4]],
            ),
            legend=alt.Legend(title=None, orient="top"),
        ),
        color=alt.value("#f8fafc"),
    )
)
st.altair_chart(
    (residual_rules + points + line_layer).properties(height=430),
    width="stretch",
)
st.markdown(
    f"**Your line:** predicted yards = **{slope:.1f}** × targets + **{intercept:.0f}**"
    + (
        f" | **Computer:** **{best_slope:.1f}** × targets + **{best_intercept:.0f}**"
        if reveal
        else ""
    ),
)
st.caption(
    "Red lines are the *residuals* (errors) of your line on the training players: the "
    "gap between each player's real yards and your prediction. Least squares picks the "
    "line that makes the sum of the **squared** red lines as small as possible.",
    help=term("residual"),
)

# --- Residual plot and honest evaluation of the least-squares line ---
if reveal:
    st.subheader("🔍 How good is the computer's line on new players?")
    train_pred = ls.predict(train[["Targets"]])
    test_pred = ls.predict(test[["Targets"]])
    score_cards(
        r2_score(y_tr, train_pred), r2_score(test[TARGET], test_pred), "R²", "{:.2f}"
    )
    st.caption(
        f"Average miss on the test players: **{mean_absolute_error(test[TARGET], test_pred):.0f} "
        "yards**.",
    )

    resid = pd.concat(
        [
            pd.DataFrame(
                {
                    "Predicted": train_pred,
                    "Residual": y_tr - train_pred,
                    "Split": "Train",
                    "True Role": train["True Role"].to_numpy(),
                },
            ),
            pd.DataFrame(
                {
                    "Predicted": test_pred,
                    "Residual": test[TARGET].to_numpy() - test_pred,
                    "Split": "Test",
                    "True Role": test["True Role"].to_numpy(),
                },
            ),
        ],
    )
    zero = (
        alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#94a3b8").encode(y="y:Q")
    )
    resid_points = (
        alt.Chart(resid)
        .mark_point(size=60, filled=True)
        .encode(
            x=alt.X("Predicted:Q", title="Predicted receiving yards"),
            y=alt.Y("Residual:Q", title="Residual (real − predicted)"),
            color=alt.Color("True Role:N", scale=role_scale(roles), legend=None),
            shape=alt.Shape(
                "Split:N",
                scale=alt.Scale(
                    domain=["Train", "Test"], range=["circle", "triangle-up"]
                ),
                legend=None,
            ),
            tooltip=["True Role", "Split", alt.Tooltip("Residual:Q", format=".0f")],
        )
    )
    st.markdown("**Residual plot**", help=term("residual"))
    st.altair_chart((zero + resid_points).properties(height=260), width="stretch")
    st.caption(
        "A good model leaves residuals that scatter randomly around 0. If one role sits "
        "clearly above or below the line, the model is systematically wrong for that "
        "role: a hint that a straight line through *targets* alone misses something.",
    )

# --- Advanced: several features ---
if advanced and features:
    st.subheader("🧮 More than one feature")
    multi = LinearRegression().fit(train[features], y_tr)
    single_r2 = r2_score(test[TARGET], ls.predict(test[["Targets"]]))
    multi_r2 = r2_score(test[TARGET], multi.predict(test[features]))
    m1, m2 = st.columns(2)
    with m1:
        metric_card("Test R²: Targets only", f"{single_r2:.3f}")
    with m2:
        metric_card(
            f"Test R²: {', '.join(features)}", f"{multi_r2:.3f}", "color:#f472b6;"
        )
    stds = train[features].std()
    coef = pd.DataFrame(
        {
            "Feature": features,
            "Weight (yards per unit)": multi.coef_,
            "Typical effect (weight × spread)": multi.coef_ * stds.to_numpy(),
        },
    )
    st.dataframe(
        coef.style.format(
            {
                "Weight (yards per unit)": "{:+.2f}",
                "Typical effect (weight × spread)": "{:+.0f} yds",
            },
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "The raw weights can't be compared directly: a weight per target and a weight per "
        "game are in different units. The **typical effect** multiplies each weight by "
        "how much that feature usually varies. A feature that carries no information, "
        "like *Games*, gets a tiny effect and doesn't improve the test R²: the model "
        "learned to (mostly) ignore it.",
    )

takeaway(
    "Linear regression draws the straight line with the smallest squared errors. "
    "R² tells you how much of the differences between players it explains, and it is "
    "only trustworthy when measured on players the model has never seen.",
)
