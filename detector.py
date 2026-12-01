"""
Detector de Spam com Machine Learning
-------------------------------------
Projeto simples para iniciantes usando scikit-learn.

Ideia: o computador "aprende" com exemplos de mensagens já
classificadas (spam ou normal) e depois tenta classificar
mensagens novas que nunca viu.

Como rodar:
    pip install scikit-learn
    python detector_spam.py
"""

# ---------------------------------------------------------------
# 1) IMPORTAÇÕES
# ---------------------------------------------------------------
# train_test_split: separa os dados em "treino" e "teste"
from sklearn.model_selection import train_test_split
# TfidfVectorizer: transforma texto em números (o modelo só entende números)
from sklearn.feature_extraction.text import TfidfVectorizer
# MultinomialNB: o algoritmo Naive Bayes, ótimo e rápido para textos
from sklearn.naive_bayes import MultinomialNB
# Pipeline: junta "transformar texto" + "modelo" em uma coisa só
from sklearn.pipeline import Pipeline
# Métricas: medem se o modelo está acertando
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------------------------------------------------------
# 2) DADOS
# ---------------------------------------------------------------
# Cada item é uma tupla: (mensagem, rótulo)
# Rótulo: "spam" = mensagem indesejada | "normal" = mensagem legítima
# Para um projeto mais forte, troque por um dataset real
# (ex.: "SMS Spam Collection" do UCI/Kaggle) — veja o fim do arquivo.
dados = [
    # --- SPAM ---
    ("Parabéns! Você ganhou um iPhone grátis, clique aqui agora", "spam"),
    ("URGENTE: sua conta foi bloqueada, clique no link para liberar", "spam"),
    ("Ganhe dinheiro fácil trabalhando de casa, sem experiência", "spam"),
    ("Promoção imperdível! 90% de desconto só hoje, compre já", "spam"),
    ("Você foi sorteado com R$ 5000, clique para receber o prêmio", "spam"),
    ("Empréstimo aprovado sem consulta ao SPC, resposta na hora", "spam"),
    ("Clique aqui e emagreça 10kg em 7 dias com este método secreto", "spam"),
    ("Seu CPF está irregular, regularize agora neste link", "spam"),
    ("Ganhe seguidores grátis no Instagram, acesse o site", "spam"),
    ("Oferta exclusiva: cartão de crédito liberado sem comprovar renda", "spam"),
    ("Último aviso! Pague agora para evitar o cancelamento da conta", "spam"),
    ("Você é o visitante número 1000! Resgate seu prêmio agora", "spam"),
    ("Investimento garantido: dobre seu dinheiro em 24 horas", "spam"),
    ("Chame no WhatsApp e ganhe um bônus grátis de cassino", "spam"),
    ("Compre remédios sem receita com entrega rápida e desconto", "spam"),
    ("Atenção: seu pacote está retido, pague a taxa neste link", "spam"),
    ("Ganhe R$ 300 por dia apostando, cadastre-se grátis agora", "spam"),
    ("Mensagem urgente do banco: confirme sua senha neste site", "spam"),
    ("Aproveite! Frete grátis e brinde exclusivo se clicar agora", "spam"),
    ("Você foi selecionado para uma oferta única, não perca", "spam"),
    # --- NORMAL ---
    ("Oi, tudo bem? Vamos almoçar amanhã ao meio-dia?", "normal"),
    ("A reunião de projeto foi remarcada para as 15h", "normal"),
    ("Não esqueça de levar o trabalho de matemática amanhã", "normal"),
    ("Mãe, cheguei em casa, pode ficar tranquila", "normal"),
    ("Segue em anexo o relatório que você pediu ontem", "normal"),
    ("Vou chegar um pouco atrasado, o trânsito está parado", "normal"),
    ("Valeu pela ajuda com o código, consegui resolver o bug", "normal"),
    ("Quer assistir o jogo hoje à noite lá em casa?", "normal"),
    ("A prova de física será na sexta, estude o capítulo 4", "normal"),
    ("Pode me mandar o endereço do restaurante, por favor?", "normal"),
    ("Parabéns pelo aniversário! Muita saúde e felicidades", "normal"),
    ("Preciso de ajuda com o exercício de Python, você pode me ajudar?", "normal"),
    ("O professor liberou a nota da atividade no sistema", "normal"),
    ("Amanhã a aula começa mais cedo, às 7h30", "normal"),
    ("Comprei o pão e o leite, mais alguma coisa do mercado?", "normal"),
    ("Obrigado pela entrevista, aguardo o retorno da equipe", "normal"),
    ("Vamos marcar o estudo em grupo no sábado de manhã?", "normal"),
    ("Já enviei o currículo para a vaga de estágio", "normal"),
    ("A consulta com o dentista é na quarta às 10h", "normal"),
    ("Me liga quando puder, quero te contar uma novidade", "normal"),
    ("pix urgente faca agora senao sua conta sera bloqueada", "spam"),
    ("preciso de um pix urgente me empresta 200 te devolvo amanha", "spam"),
    ("faz um pix pra mim agora estou precisando muito urgente", "spam"),
    ("sua chave pix foi bloqueada clique no link para desbloquear", "spam"),
    ("recebi seu pix errado devolve pra mim urgente", "spam"),
    ("promocao pix em dobro mande 100 e receba 200 agora", "spam"),
    ("resgate seu premio agora", "spam"),
    ("seu boleto venceu pague agora", "spam"),
    ("boleto falso pague urgente", "spam"),
    ("sua conta sera bloqueada clique", "spam"),
    ("voce foi sorteado clique para receber", "spam"),
    ("pague seu boleto para sua conta nao ser cancelada", "spam"),
    ("meu boleto venceu preciso pagar", "spam"),
   
]

# Separamos as mensagens (X) dos rótulos (y)
# X = "o que o modelo recebe"  |  y = "a resposta certa"
X = [mensagem for mensagem, rotulo in dados]
y = [rotulo for mensagem, rotulo in dados]

# ---------------------------------------------------------------
# 3) DIVIDIR EM TREINO E TESTE
# ---------------------------------------------------------------
# 75% das mensagens para o modelo APRENDER (treino)
# 25% para PROVAR o que aprendeu (teste), com mensagens que ele nunca viu
# random_state=42 deixa o resultado sempre igual (reprodutível)
# stratify=y garante a mesma proporção de spam/normal nos dois grupos
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# ---------------------------------------------------------------
# 4) CRIAR O MODELO
# ---------------------------------------------------------------
# O Pipeline faz duas etapas em sequência:
#   1. TfidfVectorizer: converte cada texto em números, dando mais
#      peso para palavras importantes e menos para palavras comuns.
#      lowercase=True -> "GRÁTIS" e "grátis" viram a mesma coisa
#   2. MultinomialNB: aprende quais palavras aparecem mais em spam
modelo = Pipeline([
    ("vetorizador", TfidfVectorizer(lowercase=True)),
    ("classificador", MultinomialNB()),
])

# ---------------------------------------------------------------
# 5) TREINAR
# ---------------------------------------------------------------
# .fit() é onde a "mágica" acontece: o modelo aprende com os exemplos
modelo.fit(X_treino, y_treino)

# ---------------------------------------------------------------
# 6) AVALIAR
# ---------------------------------------------------------------
# Pedimos ao modelo para prever as mensagens de teste...
previsoes = modelo.predict(X_teste)

# ...e comparamos com as respostas certas
print("=== RESULTADOS NO CONJUNTO DE TESTE ===")
print(f"Acurácia: {accuracy_score(y_teste, previsoes):.2%}\n")

# Relatório com precisão, recall e f1-score de cada classe
print(classification_report(y_teste, previsoes))

# Matriz de confusão: mostra acertos e erros
# Linhas = resposta real | Colunas = o que o modelo previu
# Ordem das classes: normal, spam
print("Matriz de confusão (normal, spam):")
print(confusion_matrix(y_teste, previsoes, labels=["normal", "spam"]))


# ---------------------------------------------------------------
# 7) USAR O MODELO COM MENSAGENS NOVAS
# ---------------------------------------------------------------
def classificar(mensagem):
    """Recebe um texto e diz se é spam ou normal, com a confiança."""
    rotulo = modelo.predict([mensagem])[0]
    # predict_proba dá a probabilidade de cada classe
    probabilidades = modelo.predict_proba([mensagem])[0]
    confianca = max(probabilidades)
    return rotulo, confianca


print("\n=== TESTANDO MENSAGENS NOVAS ===")
mensagens_novas = [
    "Clique agora e ganhe um prêmio grátis de R$ 1000",
    "Oi, você pode me mandar o resumo da aula de ontem?",
    "Sua conta será bloqueada, confirme sua senha no link",
    "Vamos jantar hoje depois do trabalho?",
]

for msg in mensagens_novas:
    rotulo, confianca = classificar(msg)
    print(f"[{rotulo.upper():6}] ({confianca:.0%}) -> {msg}")

# ---------------------------------------------------------------
# 8) MODO INTERATIVO (opcional)
# ---------------------------------------------------------------
# Digite uma mensagem e veja o que o modelo acha. Deixe vazio para sair.
print("\n=== MODO INTERATIVO ===")
while True:
    texto = input("Digite uma mensagem (ou Enter para sair): ").strip()
    if not texto:
        print("Até mais!")
        break
    rotulo, confianca = classificar(texto)
    print(f"Resultado: {rotulo.upper()} ({confianca:.0%} de confiança)\n")

# ---------------------------------------------------------------
# PRÓXIMOS PASSOS (para deixar o projeto mais forte no currículo)
# ---------------------------------------------------------------
# - Use um dataset real e grande (SMS Spam Collection, no UCI ou Kaggle)
#   com pandas: df = pd.read_csv("spam.csv")
# - Compare modelos: LogisticRegression, LinearSVC, RandomForest
# - Use cross_val_score para uma avaliação mais confiável
# - Salve o modelo com joblib.dump(modelo, "modelo_spam.joblib")
# - Crie uma interface simples com Streamlit ou uma API com Flask