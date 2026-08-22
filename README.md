# Supply Chain Control Tower

An end-to-end Supply Chain Analytics and Decision Support System built using Python, Machine Learning, and Streamlit.

The project integrates demand forecasting, inventory optimization, supplier performance analysis, and procurement risk management into a centralized analytics dashboard.

## Features

### Demand Forecasting

- Analyzes historical demand patterns
- Generates 30-day demand forecasts
- Supports product-level demand planning
- Compares forecasting approaches

### Inventory Optimization

- Calculates Safety Stock
- Calculates Reorder Point (ROP)
- Calculates Economic Order Quantity (EOQ)
- Identifies critical, reorder-required, healthy, and excess inventory
- Generates recommended order quantities

### Supplier Performance Analytics

- Measures On-Time Delivery performance
- Analyzes supplier quality
- Evaluates delivery delays
- Calculates QCDS performance scores
- Identifies supplier risks
- Recommends alternate suppliers

### Procurement Risk Management

- Combines inventory, supplier, and demand information
- Calculates Days of Inventory Cover
- Identifies stockout risks
- Calculates Procurement Risk Scores
- Assigns procurement priorities
- Generates recommended procurement actions
- Calculates Supply Continuity Scores

### Interactive Dashboard

The Streamlit dashboard provides:

- Supply chain KPI overview
- Procurement risk alerts
- Inventory analytics
- Demand forecast visualization
- Supplier performance analysis
- Procurement priority analysis
- Product and supplier filters

---

## System Architecture

```text
                    SUPPLY CHAIN CONTROL TOWER
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
        ▼                     ▼                     ▼
 DEMAND FORECASTING    INVENTORY MANAGEMENT    SUPPLIER ANALYTICS
        │                     │                     │
        ▼                     ▼                     ▼
 30-Day Forecast        Safety Stock             QCDS Score
 Forecast Analysis      Reorder Point            On-Time Delivery
                        EOQ                      Supplier Risk
                        Order Quantity           Alternate Supplier
        │                     │                     │
        └─────────────────────┼─────────────────────┘
                              │
                              ▼
                    PROCUREMENT RISK ENGINE
                              │
                              ▼
                    PRIORITY & ACTION ENGINE
                              │
                              ▼
                   STREAMLIT CONTROL TOWER
Technologies Used
Python
Pandas
NumPy
Scikit-learn
Streamlit
Plotly
Project Structure
supply-chain-control-tower/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── outputs/
│   ├── forecasts/
│   └── reports/
│
├── src/
│   ├── data_preprocessing.py
│   ├── demand_forecasting.py
│   ├── inventory_optimization.py
│   ├── supplier_analytics.py
│   └── procurement_risk.py
│
├── requirements.txt
└── README.md
Installation

Clone the repository:

git clone https://github.com/YOUR_USERNAME/supply-chain-control-tower.git

Navigate to the project:

cd supply-chain-control-tower

Create a virtual environment:

python -m venv venv

Activate the virtual environment.

Windows:

venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt
Running the Project

Run the analytics pipeline in the following order:

python src/data_preprocessing.py
python src/demand_forecasting.py
python src/inventory_optimization.py
python src/supplier_analytics.py
python src/procurement_risk.py

Start the dashboard:

streamlit run dashboard/app.py
Key Business Metrics

The system tracks:

Demand Forecast
Forecast Accuracy
Safety Stock
Reorder Point
EOQ
Current Inventory
Inventory Gap
Days of Inventory Cover
On-Time Delivery
Supplier Quality
QCDS Score
Procurement Risk Score
Supply Continuity Score
Business Value

This project demonstrates how supply chain data can be transformed into actionable procurement and planning decisions.

The system helps answer questions such as:

Which products are at risk of stockout?
Which products require immediate procurement?
How much inventory should be ordered?
Which suppliers are underperforming?
Which suppliers should be monitored or replaced?
What procurement actions should be prioritized?
Where are the major supply continuity risks?
Future Improvements
Integration with ERP systems
Automated Purchase Requisition generation
Real-time inventory updates
Advanced forecasting models
Supplier benchmarking
Email alerts for critical procurement risks
Power BI integration
Cloud deployment
Author

Elaina Herald

Computer Science Engineering Student
Amrita Vishwa Vidyapeetham, Chennai

GitHub: https://github.com/Elaina2005