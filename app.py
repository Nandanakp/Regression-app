import streamlit as st
import pandas as pd
import statsmodels.api as sm

st.set_page_config(page_title="Linear Regression App", layout="wide")
st.title("Linear Regression App")
st.write("Upload a CSV, pick your Y and X variables, and get the full regression output.")

uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded is not None:
    df = pd.read_csv(uploaded)
    st.subheader("Data preview")
    st.dataframe(df.head())

    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    if len(numeric_cols) < 2:
        st.error("Your file needs at least two numeric columns to run a regression.")
    else:
        y_var = st.selectbox("Choose your Y variable (dependent)", numeric_cols)
        x_options = [c for c in numeric_cols if c != y_var]
        x_vars = st.multiselect("Choose your X variables (independent)", x_options)

        if st.button("Run regression"):
            if not x_vars:
                st.error("Please pick at least one X variable.")
            else:
                data = df[[y_var] + x_vars].dropna()
                dropped = len(df) - len(data)
                if dropped > 0:
                    st.info(f"Dropped {dropped} rows with missing values.")

                if len(data) <= len(x_vars) + 1:
                    st.error("Not enough rows to run this regression.")
                else:
                    X = sm.add_constant(data[x_vars])
                    y = data[y_var]
                    model = sm.OLS(y, X).fit()

                    st.subheader("Model fit")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("R-squared", f"{model.rsquared:.4f}")
                    c2.metric("Adjusted R-squared", f"{model.rsquared_adj:.4f}")
                    c3.metric("F-statistic", f"{model.fvalue:.4f}")
                    c4.metric("F p-value", f"{model.f_pvalue:.4g}")

                    st.subheader("Coefficients")
                    results = pd.DataFrame({
                        "Coefficient": model.params,
                        "Std. Error": model.bse,
                        "t-statistic": model.tvalues,
                        "p-value": model.pvalues,
                    })
                    st.dataframe(results.style.format("{:.4f}"))

                    with st.expander("Full statsmodels summary"):
                        st.text(model.summary().as_text())
else:
    st.info("Upload a CSV to get started.")
