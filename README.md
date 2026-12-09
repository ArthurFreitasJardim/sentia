# SentIA — Analisador Inteligente de Avaliações

Protótipo acadêmico em português para classificar avaliações como **positivas** ou **negativas**. Se a maior probabilidade do classificador for menor que 0,60, a interface mostra **inconclusivo**. Não é um serviço de produção e a probabilidade não garante acerto.

## Rodar localmente

Python 3.10 ou superior:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python treinar.py --demo
streamlit run app.py
```

O corpus didático pequeno incluído permite inicializar a demonstração sem download. **Ele não equivale à base Olist nem serve para afirmar que as metas de qualidade foram atendidas.**

## Treinar com Olist

Obtenha no Kaggle o *Brazilian E-Commerce Public Dataset by Olist* e coloque `olist_order_reviews_dataset.csv` em `dados/`. O uso deve respeitar a licença CC BY-NC-SA 4.0 e a atribuição ao conjunto original. Execute:

```bash
python treinar.py
```

O script limpa espaços, remove linhas sem comentário, notas inválidas, textos menores que três caracteres e duplicatas; nota 1–2 vira negativa, 4–5 positiva e nota 3 é descartada. Divide estratificadamente com semente 42 em 70% treino, 15% validação e 15% teste. O TF-IDF é ajustado no treino e o classificador é regressão logística com pesos balanceados. O script salva pipeline com `joblib` e métricas/matriz em `relatorios/metricas_treinamento.json`. Revise os resultados: metas planejadas no projeto são F1 macro ≥ 0,75, recall negativo ≥ 0,70 e F1 macro acima do baseline majoritário. Não declare aprovação se falharem.

## Testes

```bash
pytest -q
```

Os testes incluídos cobrem a função de inferência, resultado inconclusivo e limites de entrada com previsões controladas. Eles não substituem execução do treinamento Olist, teste independente, validação visual/de implantação nem testes com usuários.

## Publicação (Streamlit Community Cloud)

1. Suba o conteúdo desta pasta para um repositório GitHub.
2. Para publicar a demonstração pronta, inclua `artefatos/modelo.joblib` treinado com `python treinar.py --demo` e `requirements.txt`.
3. Em <https://share.streamlit.io>, conecte o repositório, selecione `app.py` e publique. Abra a URL gerada em janela anônima e teste uma avaliação. Para a entrega final do estudo, substitua o artefato de demonstração por um treinado com Olist, rode testes e atualize o relatório.

A inferência hospedada ocorre em servidor remoto. O app não persiste entradas intencionalmente; não digite dados pessoais. A hospedagem gratuita pode hibernar e não garante disponibilidade contínua.

## Estrutura

- `app.py`: interface Streamlit e avisos.
- `modelo.py`: validação, carregamento e previsão.
- `treinar.py`: preparação de dados, treino, avaliação e exportação offline.
- `dados/demo_reviews.csv`: corpus didático de inicialização.
- `artefatos/modelo.joblib`: artefato demonstrativo gerado localmente.
- `testes/`: testes automatizados da inferência.
- `relatorios/`: métricas locais geradas pelo treinamento; não confundir demonstração com evidência Olist.

## Ética e limites

Dados públicos ainda exigem respeito à licença, minimização e atribuição. Não publicar comentários identificáveis ou arquivo bruto no repositório. Não coletar nem armazenar entradas da interface. Explicar a inferência remota, limitar o texto a 500 caracteres, permitir resposta inconclusiva e comunicar incerteza. As etiquetas derivadas de notas são aproximações ruidosas de sentimento; o sistema não deve embasar decisões de alto impacto.

## Enviar ao GitHub

Crie um repositório vazio no GitHub (sem README inicial), abra o terminal dentro desta pasta e execute:

```bash
git init
git add .
git commit -m "Entrega inicial do SentIA"
git branch -M main
git remote add origin https://github.com/SEU-USUARIO/sentia.git
git push -u origin main
```

Troque `SEU-USUARIO` pelo seu nome de usuário e ajuste o endereço para o repositório criado. Não inclua o CSV bruto Olist nem credenciais.
