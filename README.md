# BioTechOps Golden Batch Monitor

## Overview
A Digital Twin dashboard for upstream bioreactor monitoring, designed to detect metabolic anomalies like the "Lactate Shift" failure.

## Features
- **Synthetic Data Generation**: Simulates realistic fermentation dynamics.
- **MSPC Modeling**: Uses PCA, Hotelling's T2, and SPE for fault detection.
- **Real-time Dashboard**: Streamlit-based visualization of process trajectories and control charts.

## Usage
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the dashboard:
   ```bash
   streamlit run app.py
   ```
