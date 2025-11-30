import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from src.data_loader import BatchDataLoader
from src.model import GoldenBatchModel

# Page Config
st.set_page_config(page_title="BioTechOps: Golden Batch Monitor", layout="wide")

# --- CSS Styling ---
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #4e8cff;
    }
    .status-ok { color: green; font-weight: bold; }
    .status-warning { color: orange; font-weight: bold; }
    .status-critical { color: red; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# --- Data & Model Loading ---
@st.cache_resource
def load_and_train():
    loader = BatchDataLoader()
    data = loader.load_data()
    
    feature_cols = ['Glucose', 'Lactate', 'pH', 'Temperature', 'Agitation', 'Dissolved_Oxygen']
    X_train = loader.prepare_training_data(feature_cols)
    
    model = GoldenBatchModel(n_components=0.95)
    model.fit(X_train, feature_names=feature_cols)
    
    return loader, model, feature_cols

loader, model, feature_cols = load_and_train()

# --- Sidebar ---
st.sidebar.title("BioTechOps Monitor")
st.sidebar.markdown("## Batch Selection")

batch_ids = loader.get_batch_ids()
# Separate Golden and Faulty for easier selection
golden_ids = [b for b in batch_ids if 'Batch_G' in b]
faulty_ids = [b for b in batch_ids if 'Batch_F' in b]

batch_type = st.sidebar.radio("Select Batch Type:", ["Golden Reference", "Simulated Fault"])
selected_batch_id = st.sidebar.selectbox(
    "Select Batch ID:", 
    golden_ids if batch_type == "Golden Reference" else faulty_ids
)

# --- Main Content ---
st.title("🧬 BioTechOps: Golden Batch Monitor")
st.markdown(f"### Monitoring: `{selected_batch_id}`")

# Get Data for Selected Batch
batch_data = loader.get_batch_data(selected_batch_id)
X_batch = batch_data[feature_cols].values
time = batch_data['Time'].values

# Run Model
t2, spe = model.predict(X_batch)
pc1 = model.get_pc1_trajectory(X_batch)

# Determine Status (Last Time Point)
current_spe = spe[-1]
current_t2 = t2[-1]
status = "NORMAL"
status_color = "status-ok"

if current_spe > model.spe_limit:
    status = "CRITICAL FAULT"
    status_color = "status-critical"
elif current_t2 > model.t2_limit:
    status = "WARNING (Drift)"
    status_color = "status-warning"

# --- Top Metrics ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"<div class='metric-card'><b>Process Status</b><br><span class='{status_color}'>{status}</span></div>", unsafe_allow_html=True)
with col2:
    st.metric("Current Time", f"{time[-1]:.1f} h")
with col3:
    st.metric("SPE (Residual)", f"{current_spe:.2f}", delta=f"{model.spe_limit:.2f} Limit", delta_color="inverse")
with col4:
    st.metric("T2 (Model)", f"{current_t2:.2f}", delta=f"{model.t2_limit:.2f} Limit", delta_color="inverse")

# --- Visualizations ---

# 1. Golden Tunnel (PC1)
st.subheader("1. Golden Tunnel (PC1 Trajectory)")
fig_tunnel = go.Figure()
# Add "Golden" bands (approximate based on training data, or just use static for demo)
# For a real app, we'd calculate the envelope of all golden batches.
# Here, we'll just plot the current batch vs a 'center' line.
fig_tunnel.add_trace(go.Scatter(x=time, y=pc1, mode='lines', name='Current Batch', line=dict(color='blue', width=2)))
fig_tunnel.add_hrect(y0=-3, y1=3, line_width=0, fillcolor="green", opacity=0.1, annotation_text="Golden Region")
fig_tunnel.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=20))
st.plotly_chart(fig_tunnel, use_container_width=True)

# 2. Control Charts (SPE & T2)
st.subheader("2. Multivariate Control Charts")
c1, c2 = st.columns(2)

with c1:
    fig_spe = go.Figure()
    fig_spe.add_trace(go.Scatter(x=time, y=spe, mode='lines', name='SPE', line=dict(color='red')))
    fig_spe.add_hline(y=model.spe_limit, line_dash="dash", line_color="black", annotation_text="Limit (99%)")
    fig_spe.update_layout(title="Squared Prediction Error (SPE)", height=300)
    st.plotly_chart(fig_spe, use_container_width=True)

with c2:
    fig_t2 = go.Figure()
    fig_t2.add_trace(go.Scatter(x=time, y=t2, mode='lines', name='T2', line=dict(color='orange')))
    fig_t2.add_hline(y=model.t2_limit, line_dash="dash", line_color="black", annotation_text="Limit (99%)")
    fig_t2.update_layout(title="Hotelling's T2", height=300)
    st.plotly_chart(fig_t2, use_container_width=True)

# 3. Root Cause Analysis (Contribution Plot)
# Only show if there's a fault in the selected batch (checking max SPE)
if np.max(spe) > model.spe_limit:
    st.subheader("3. Root Cause Analysis (Contribution Plot)")
    st.markdown("Identifying variables contributing to the deviation at the point of maximum error.")
    
    # Find index of max error
    max_err_idx = np.argmax(spe)
    fault_time = time[max_err_idx]
    
    contributions = model.get_contributions(X_batch[max_err_idx])
    
    fig_contrib = go.Bar(
        x=contributions['Variable'],
        y=contributions['Contribution'],
        marker_color='crimson'
    )
    layout = go.Layout(title=f"Variable Contributions at Time {fault_time:.1f}h")
    st.plotly_chart(go.Figure(data=fig_contrib, layout=layout), use_container_width=True)

# 4. Biological Context (Raw Data)
st.subheader("4. Biological Process Trends")
fig_bio = make_subplots(rows=2, cols=2, subplot_titles=("Glucose & Lactate", "pH", "Temperature", "Agitation"))

# Glucose/Lactate
fig_bio.add_trace(go.Scatter(x=time, y=batch_data['Glucose'], name='Glucose', line=dict(color='blue')), row=1, col=1)
fig_bio.add_trace(go.Scatter(x=time, y=batch_data['Lactate'], name='Lactate', line=dict(color='orange')), row=1, col=1)

# pH
fig_bio.add_trace(go.Scatter(x=time, y=batch_data['pH'], name='pH', line=dict(color='green')), row=1, col=2)

# Temp
fig_bio.add_trace(go.Scatter(x=time, y=batch_data['Temperature'], name='Temp', line=dict(color='red')), row=2, col=1)

# Agitation
fig_bio.add_trace(go.Scatter(x=time, y=batch_data['Agitation'], name='Agitation', line=dict(color='purple')), row=2, col=2)

fig_bio.update_layout(height=600)
st.plotly_chart(fig_bio, use_container_width=True)
