import json
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from spending.data import DEFAULT, ROOT, F, Y, read
from spending.predict import RUNS, load, predict, contributions
from spending.train import partition, scores

EXAMPLE = json.loads((ROOT/"examples/customer.json").read_text())


@pytest.mark.parametrize("run",RUNS)
def test_saved_run(run):
    frame,_ = read()
    train,test = partition(frame,run)
    model,m = load(run)
    assert m["train"] == train.index.tolist() and m["test"] == test.index.tolist()
    assert set(m["train"]).isdisjoint(m["test"])
    assert list(model.feature_names_in_) == F == m["features"]
    np.testing.assert_allclose(model[0].mean_, train[F].mean())
    actual = scores(test[Y],model.predict(test[F]))
    saved = json.loads((ROOT/"runs"/run/"metrics.json").read_text())
    assert actual == pytest.approx(saved["model"],abs=1e-8)
    other = dict(EXAMPLE)
    other[F[-1]] += 1
    delta = predict(model,other)-predict(model,EXAMPLE)
    assert delta == pytest.approx(model[-1].coef_[-1]/model[0].scale_[-1])
    assert contributions(model,EXAMPLE,other).sum() == pytest.approx(delta)
    assert contributions(model,EXAMPLE,EXAMPLE).sum() == 0
    nb=json.loads((ROOT/"reports/customer_spending.executed.ipynb").read_text())
    printed="".join(nb["cells"][-1]["outputs"][0]["text"])
    assert float(dict(line.split() for line in printed.splitlines())[run]) == pytest.approx(predict(model,EXAMPLE),abs=1e-8,rel=0)


@pytest.mark.parametrize("problem",["missing","duplicate","infinite","header","count","numeric"])
def test_invalid_csv(tmp_path,problem):
    d = pd.read_csv(DEFAULT)
    if problem=="missing": d.loc[1,"Email"]=None
    if problem=="duplicate": d.loc[1,"Email"]=d.Email[0]
    if problem=="infinite": d.loc[1,F[0]]=np.inf
    if problem=="numeric": d[F[0]]=d[F[0]].astype(str); d.loc[0,F[0]]="bad"
    if problem=="header": d=d.rename(columns={Y:"unexpected"})
    if problem=="count": d=d.iloc[1:]
    path=tmp_path/"customers"
    d.to_csv(path,index=False)
    with pytest.raises(ValueError):
        read(path)


def test_app():
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
    for run in RUNS:
        app.selectbox[0].select(run).run()
        estimate = predict(load(run)[0],EXAMPLE)
        assert app.metric[0].value == f"${estimate:,.2f}"
        app.checkbox[0].check().run()
        app.number_input[-1].set_value(4.5).run()
        assert app.metric[1].value == f"${predict(load(run)[0], dict(EXAMPLE, **{F[-1]:4.5})):,.2f}"
        assert not app.exception
        app.button[1].click().run()
        app.radio[0].set_value("Experiment results").run()
        assert not app.exception
        app.radio[0].set_value("Estimate spending").run()
