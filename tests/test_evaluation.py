from solution.evaluation import f1
def test_f1():
    assert f1([True,False],[True,False]) == 1.0
    assert f1([True],[False]) == 0.0
