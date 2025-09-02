import streamlit as st
import pandas as pd
import numpy as np

# =========================
# Load Excel Data
# =========================
file_path = "KSA Multpliers_Leontief.xlsx"

# Read Technical Coefficient Matrix (A)
A = pd.read_excel(file_path, sheet_name=0, usecols="B:O", skiprows=49, nrows=16)
sectors = A.columns.tolist()

# Identity matrix
I = np.identity(A.shape[0])

# Leontief inverse (I - A)^(-1)
L = np.linalg.inv(I - A.values)

# Backward linkages (sum of columns)
backward_linkages = L.sum(axis=0)

# Forward linkages (sum of rows)
forward_linkages = L.sum(axis=1)

# =========================
# Functions
# =========================
def run_demand_shock(sector_idx, shock_percent):
    """
    Apply a demand shock to one sector and compute output changes.
    """
    # Final demand vector (all zeros except shocked sector)
    f = np.zeros((A.shape[0], 1))
    f[sector_idx] = shock_percent / 100.0   # Convert % to fraction

    # Output change = Leontief inverse * final demand shock
    delta_x = L @ f
    return delta_x.flatten()

def interpret_linkages(backward_linkages, forward_linkages):
    """
    Interpret backward and forward linkages.
    """
    interpretations = []
    b_threshold = backward_linkages.mean()
    f_threshold = forward_linkages.mean()

    for i, sector in enumerate(sectors):
        if backward_linkages[i] > b_threshold:
            b_text = "strong backward linkages"
        else:
            b_text = "weak backward linkages"

        if forward_linkages[i] > f_threshold:
            f_text = "strong forward linkages"
        else:
            f_text = "weak forward linkages"

        interpretations.append(
            f"🔹 {sector}: {b_text}, {f_text} "
            f"(Backward = {backward_linkages[i]:.2f}, Forward = {forward_linkages[i]:.2f})"
        )
    return interpretations

# =========================
# Streamlit App UI
# =========================
st.title("🇸🇦 KSA Input–Output Model")
st.write("Interactive tool using Leontief inverse and multipliers.")

# --- User input ---
sector_choice = st.selectbox("Select a sector for shock:", sectors)
shock_value = st.slider("Enter demand shock (%):", -50, 100, 10)

# --- Run model ---
sector_idx = sectors.index(sector_choice)
delta_output = run_demand_shock(sector_idx, shock_value)

# --- Results table ---
st.subheader("Sectoral Output Changes")
results_df = pd.DataFrame({
    "Sector": sectors,
    "Output Change (%)": (delta_output * 100).round(2)
})
st.dataframe(results_df)

# --- Chart ---
st.bar_chart(results_df.set_index("Sector"))

# --- Linkages ---
st.subheader("Backward and Forward Linkages")
linkages_df = pd.DataFrame({
    "Sector": sectors,
    "Backward Linkage": backward_linkages.round(2),
    "Forward Linkage": forward_linkages.round(2)
})
st.dataframe(linkages_df)

# --- Interpretations ---
st.subheader("Interpretation")
for line in interpret_linkages(backward_linkages, forward_linkages):
    st.write(line)

# =========================
# Export Option
# =========================
st.download_button(
    label="Download Results as CSV",
    data=results_df.to_csv(index=False).encode("utf-8"),
    file_name="IO_results.csv",
    mime="text/csv"
)