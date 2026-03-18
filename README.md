# Beam Decision Tree

This code has been mainly tested using Python 3.12.7, however we used python 3.5 to run [corels](https://pycorels.readthedocs.io/en/latest/).

We created a notebook for the experiment on each state-of-the-art dataset. They can be executed after installing the dependencies in a python environment using:

```shell 
pip install -r requirements.txt
```

The rules generated for each dataset are stored as `csv` files under the folder `outputs`.
- Rules generated for the Bank marketing dataset:
    - by BDT using [GFOIL](./outputs/bank-marketing_BDT_gfoil.csv), [GINI](./outputs/bank-marketing_BDT_gini.csv),
    - by [CORELS](./outputs/bank-marketing_CORELS.csv),
    - by [RRL](./outputs/bank-marketing_RRL.csv).
- Rules generated for the Compas Recidivism dataset:
    - by BDT using [GFOIL](./outputs/Compas%20Recidivism_BDT_gfoil.csv), [GINI](./outputs/Compas%20Recidivism_BDT_gini.csv),
    - by [CORELS](./outputs/Compas%20Recidivism_CORELS.csv).
- Rules generated for the Mushroom dataset:
    - by BDT using [GFOIL](./outputs/mushroom_BDT_gfoil.csv), [GINI](./outputs/mushroom_BDT_gini.csv),
    - by [SBRL](./outputs/mushroom_BRL.csv).
- Rule generated for the IBM Telco churn dataset:
    - by BDT using [GFOIL](./outputs/telco_BDT_gfoil.csv), [GINI](./outputs/telco_BDT_gini.csv),
    - by [SBRL](./outputs/telco_BRL.csv).


A nicer way to navigate the results of our experiment is to use the streamlit app that we built by running:

```shell 
streamlit run .\streamlitapp\xdt_viz_app.py
```

The previous command will start a local webapp showing the results in a user-friendly way.