# 텍스트 내 불필요한 문자 제거 및 패턴 검색을 위한 정규표현식 라이브러리
import re

# 결과 폴더 생성, 파일 저장 등 운영체제 관련 기능을 사용하기 위한 라이브러리
import os

# 텐서(Tensor) 생성 및 단어 빈도 계산을 수행하기 위한 PyTorch 라이브러리
import torch

# 단어 빈도 데이터를 DataFrame 형태로 저장 및 분석하기 위한 라이브러리
import pandas as pd

# 워드클라우드 및 막대그래프 시각화를 위한 라이브러리
import matplotlib.pyplot as plt

# 단어 빈도 데이터를 기반으로 워드클라우드를 생성하기 위한 라이브러리
from wordcloud import WordCloud

# 한국어 자연어 처리 및 형태소 분석을 위한 Okt 형태소 분석기
from konlpy.tag import Okt

# 1. 텍스트 수집
text = """
향후 3D 통한 콘텐츠 제작 및 활동 전개 청신호
인수합병 통해 브레이브 그룹 코리아 설립

국내 최대급 버튜버 기업 '스텔라이브'가 16일 일본 버튜버 IP 플랫폼 솔루션 기업인 '브레이브 그룹'에 인수 합병됐다고 밝혔다.

스텔라이브 측은 "지난 1년간 브레이브 그룹과의 협업을 진행해 왔으며, 이를 통해 같은 꿈과 방향성을 가지고 있다는 것을 확인했고, 앞으로의 여정을 함께 할 생각"이라고 공식 홈페이지를 통해 밝혔다.

또한, 브레이브 그룹에 합류하더라도 지금까지 해온 것이 없어지거나 경영권이 변하는 일은 없으며, 팬들과 함께 지금까지 모은 기반은 그대로 지킬 것이라고 확답했다. 이를 통해 팬들은 스텔라이브만이 가진 매력과 색이 그대로 유지되면서 더 많은 좋은 콘텐츠가 만들어질 것으로 기대하고 있다.

인수 이전에도 스텔라이브가 정기적으로 공개한 3D 콘텐츠 제작에 브레이브 그룹이 계속 협력해온 것으로 알려져 있다. 최근 공개된 2기생의 3D콘텐츠도 팬들 사이에서는 높은 퀄리티로 호평을 받은 바 있다.

브레이브 그룹은 자사 공식 홈페이지를 통해 "한국 버튜버 시장은 규모 면에서 일본, 미국에 이어 세계 3위에 들어갈 정도로 존재감이 크다"며 "브레이브 그룹과 스텔라이브가 함께 세계를 울릴 프로젝트를 목표로 할 것"이라고 전했다.

또한, 향후 스텔라이브의 운영 방침 및 경영 체제는 그대로 유지할 것이며, 제작 지원 및 머전다이징, 굿즈 판매 등에서 브레이브 그룹의 자산을 활용해 사업 성장을 다각도로 촉진할 계획이라고 강조했다.

스텔라이브는 현재 9명의 버튜버가 소속된 기업이다. 치지직을 통해 방송을 진행하며 음악, 게임 및 기타 콘텐츠를 통해 다양한 사업을 진행하고 있다. 현존 버추얼 기업 가운데 실시간 평균 시청자, 총 시청 시간 등 스트리밍 지표에서 독보적 1위를 점유하고 있다.

작년 말에는 1기생 아야츠노 유니의 솔로 콘서트를 성공적으로 마친 바 있다. 인터넷 방송업계에서 큰 화제가 된 GTA5 인생 서버 '봉누도'의 서버를 후원하면서 영향력을 늘려가기도 했다.

브레이브 그룹은 일본 내외로 18개의 계열사를 통해 버튜버 관련 사업을 진행하고 있다. 주로 IP 솔루션과 계열사의 기술 지원 등을 담당하는 중이다. 이번 스텔라이브와의 합병을 통해 '브레이브 그룹 코리아(Brave group Korea)'를 설립, 한국으로 사업 영역을 넓혀나갈 계획이다.
"""

# 결과 폴더 생성
os.makedirs("result", exist_ok=True)

# 2. 텍스트 정제
clean_text = re.sub(r"[^ㄱ-ㅎㅏ-ㅣ가-힣a-zA-Z0-9\s]", " ", text)
clean_text = re.sub(r"\s+", " ", clean_text).strip()

print("정제된 텍스트:")
print(clean_text)

# 3. 형태소 분석
okt = Okt()
nouns = okt.nouns(clean_text)

# 4. 불용어 제거
stopwords = [
    "것", "수", "등", "및", "를", "은", "는", "이", "가",
    "에", "의", "도", "로", "으로", "하다", "통해", "또한",
    "지금", "이번", "현재", "관련", "정도", "계획", "진행"
]

nouns = [
    word for word in nouns
    if len(word) >= 2 and word not in stopwords
]

print("\n추출된 명사:")
print(nouns)

# 5. 단어를 숫자 ID로 변환
vocab = sorted(set(nouns))
word_to_id = {word: idx for idx, word in enumerate(vocab)}
word_ids = [word_to_id[word] for word in nouns]

# 6. PyTorch Tensor 변환
word_tensor = torch.tensor(word_ids, dtype=torch.long)

print("\nPyTorch Tensor:")
print(word_tensor)

# 7. 단어 빈도 계산
word_counts_tensor = torch.bincount(word_tensor)

word_freq = {
    vocab[i]: int(word_counts_tensor[i].item())
    for i in range(len(vocab))
}

word_freq = dict(
    sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
)

print("\n단어 빈도:")
print(word_freq)

# CSV 저장
df = pd.DataFrame(
    list(word_freq.items()),
    columns=["word", "count"]
)
df.to_csv("result/word_frequency.csv", index=False, encoding="utf-8-sig")

# 8. 워드클라우드 생성
font_path = "C:/Windows/Fonts/malgun.ttf"

wordcloud = WordCloud(
    font_path=font_path,
    width=900,
    height=600,
    background_color="white"
).generate_from_frequencies(word_freq)

plt.figure(figsize=(10, 7))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Korean News WordCloud")
plt.savefig("result/wordcloud.png")
plt.show()

# 9. 상위 20개 단어 시각화
top20 = df.head(20)

plt.figure(figsize=(12, 6))
plt.bar(top20["word"], top20["count"])
plt.title("Top 20 Word Frequency")
plt.xlabel("Word")
plt.ylabel("Frequency")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("result/top20_words.png")
plt.show()