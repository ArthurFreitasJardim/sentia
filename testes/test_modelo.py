import pytest
from modelo import analisar

class FakePipeline:
    classes_=["negativo","positivo"]
    def __init__(self,p): self.p=p
    def predict_proba(self,textos): return [self.p]

def pacote(p): return {"pipeline":FakePipeline(p),"versao":"teste"}

def test_resultado_positivo():
    r=analisar("Entrega muito rápida e produto ótimo",pacote([.1,.9]))
    assert r["sentimento"]=="positivo" and r["confianca"]==pytest.approx(.9)

def test_inconclusivo_abaixo_do_limite():
    assert analisar("Uma avaliação ambígua",pacote([.45,.55]))["sentimento"]=="inconclusivo"

@pytest.mark.parametrize("texto",["", " oi", "x"*501])
def test_entrada_invalida(texto):
    with pytest.raises(ValueError): analisar(texto,pacote([.5,.5]))

def test_resultado_negativo():
    assert analisar("Produto chegou quebrado",pacote([.88,.12]))["sentimento"]=="negativo"
