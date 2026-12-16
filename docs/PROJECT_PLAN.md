# Financial Volatility Forecasting – Projektplan v1.1

Nov 28, 2026 · @Anomandaris

## Status och ändringslogg

Version 1.1 är den fastställda planen för implementationen. Den bygger på Version 1.0 och ändrar bara det som annars skulle ge tvetydig implementation, felaktiga slutsatser eller onödig omfattning. Varje ändring ska kunna motiveras; framtida ändringar loggas på samma sätt.

**Primärt område:** Quantitative Finance. **Sekundära områden:** Signal Processing, Machine Learning, Applied Mathematics. **Språk:** Python. **Repo-språk:** engelska (kod, kommentarer, README).

| # | Ändring från v1.0 | Motivering |
| --- | --- | --- |
| 1 | Konkret tidsindelning: utveckling 2010–2019, slutligt test 2020-01-01 till senaste datum | v1.0 sa "orörd testperiod" men angav ingen. Utan fasta datum går det inte att implementera eller pre-registrera. |
| 2 | Purge formulerad via labelns sluttid: träningsrad s får användas vid ursprung t endast om s + 5 ≤ t | "De fem sista raderna" är rätt men tvetydigt när omträning inte sker varje dag. |
| 3 | HAR skattas på log-skala (log-HAR) som primär variant, nivå-HAR som sekundär | v1.0 tränade ML på ln RV men skrev HAR på nivå. Jämförelsen måste ske på samma skala. |
| 4 | HAR-OLS och "HAR/Ridge med basfeatures" slås ihop | Med tre features ger Ridge och OLS i praktiken samma modell. Färre konfigurationer = mindre datasnokning. |
| 5 | Utvärderingsmått: QLIKE och MSE på variansskalan är primära, MAE och RMSE på volatilitetsskalan är sekundära | Patton (2011): bara vissa förlustfunktioner rangordnar modeller korrekt när RV är en brusig proxy. MAE gör det inte. |
| 6 | Bias-korrektionen s² skattas på out-of-sample-residualer (inre validering), inte in-sample | In-sample-residualer underskattar spridningen, särskilt för XGBoost. |
| 7 | Benchmarks definieras exakt (historisk vol, EWMA-timing, VIX rå och kalibrerad) | Annars blir "historisk volatilitet" en tolkningsfråga. |
| 8 | Fyra förregistrerade huvudjämförelser i stället för DM-test "på utvalda modeller" | Begränsar antalet tester och gör slutsatserna försvarbara. |
| 9 | VIX-tidsstämpel (16:15 ET) dokumenteras som liten informationsläcka | VIX stänger 15 min efter SPY. Effekten är liten men ska nämnas. |
| 10 | Range-gruppen, VIX9D och leave-one-group-out flyttas till valfritt | Håller kärnan genomförbar. Lätta att lägga till om tid finns. |
| 11 | Resultat produceras av skript med config, inte av notebooks | Reproducerbarhet: notebooks läser sparade resultat. |
| 12 | Rådata committas inte till publikt repo | Yahoos villkor och repostorlek. Nedladdningsskript + metadata räcker. |
| 13 | Kärna och valfritt markeras per fas, med tidsuppskattning | Projektet ska vara visningsbart efter fas 3, inte först i slutet. |

## 1. Projektöversikt och syfte

Projektet undersöker om signalbehandling och maskininlärning kan förbättra prognoser av framtida realiserad volatilitet jämfört med etablerade statistiska modeller. Fokus är volatilitet, inte kursriktning, eftersom volatilitet är väldefinierad och central för riskhantering, derivatprissättning, portföljallokering och handel.

Målet är inte att implementera så många avancerade metoder som möjligt. Målet är att avgöra om de tillför prediktiv information jämfört med enklare alternativ, med en metodik som håller för granskning.

Projektet ska visa förmåga att:

- Formulera ett finansiellt prediktionsproblem och härleda dess matematiska storheter.
- Förstå och tillämpa statistiska, finansiella och signalbehandlingsbaserade modeller.
- Utveckla och utvärdera ML-modeller med korrekt tidsseriemetodik.
- Identifiera och förhindra data leakage och look-ahead bias.
- Tolka empiriska resultat kritiskt, även negativa.
- Skriva modulär, testad och reproducerbar Python-kod.

### 1.1 Forskningsfråga

**Kan signalbehandling och maskininlärning förbättra prognoser av femdagars framtida realiserad varians för SPY jämfört med etablerade statistiska och finansiella benchmarkmodeller?**

Delfrågor:

1. Hur väl prognostiserar etablerade modeller (historisk vol, EWMA, GARCH, HAR, VIX) framtida realiserad varians?
2. Förbättrar maskininlärning dessa prognoser?
3. Tillför Kalmanfilter och Fourieranalys information utöver grundfeatures?
4. Är förbättringarna statistiskt trovärdiga och robusta över marknadsregimer?

### 1.2 Hypoteser

- **H1:** Historisk vol, EWMA, GARCH och HAR ger prognoser som är bättre än en naiv konstant (träningsmedelvärdet).
- **H2:** VIX innehåller prediktiv information utöver historisk realiserad varians (HAR+VIX slår HAR).
- **H3:** XGBoost förbättrar prognoserna jämfört med HAR genom icke-linjära samband och interaktioner.
- **H4:** Kalmanfiltrerad log-varians tillför information utöver EWMA och HAR-features.
- **H5:** FFT-baserade features tillför information utöver rullande volatilitetsmått.

Hypoteserna är frågor att pröva, inte förväntningar. Ett välgrundat negativt resultat är ett fullgott forskningsresultat. Min förhandsbedömning är att H1 och H2 bekräftas, H3 ger en liten eller ingen förbättring, och H4–H5 sannolikt inte bekräftas. Det är skäl att pröva dem ordentligt, inte att avstå.

## 2. Data och tillgångsuniversum

Daglig data 2010-01-01 till senaste tillgängliga datum hämtas med `yfinance`, med `auto_adjust=True` för ETF:er. yfinance är ett inofficiellt gränssnitt; justeringar och API-beteende kan ändras, och det dokumenteras som en begränsning.

| Ticker | Tillgång | Roll |
| --- | --- | --- |
| SPY | S&P 500 ETF | Prediktionsmål |
| QQQ | Nasdaq-100 ETF | Förklarande variabel |
| IWM | Russell 2000 ETF | Förklarande variabel |
| TLT | Long-Term Treasury ETF | Förklarande variabel |
| GLD | Gold ETF | Förklarande variabel |
| ^VIX | CBOE Volatility Index | Förklarande variabel och benchmark (ingen volym) |

QQQ och IWM kan bli egna prediktionsmål i en senare version.

### 2.1 VIX

VIX är 30-dagars implicit volatilitet från S&P 500-optioner, inte framtida realiserad volatilitet. En rå femdagarsbenchmark är:

```latex
\widehat{RV}^{VIX}_{t,5} = \left(\frac{VIX_t}{100}\right)^2 \frac{5}{252}
```

VIX ligger i genomsnitt över efterföljande realiserad volatilitet (variance risk premium), så den råa benchmarken förväntas överskatta. Därför används även en kalibrerad variant (se 7.5).

**Tidsstämpel:** VIX officiella stängning beräknas 16:15 ET, medan ETF:erna stänger 16:00 ET. VIX vid dag t innehåller alltså 15 minuter information som ligger efter SPY-stängningen och därmed inom r(t+1). Effekten bedöms som liten och accepteras, men dokumenteras i README. En robusthetskontroll är att lagga VIX en dag och se om resultaten ändras.

`^VIX9D` (från ca 2011) ligger närmare femdagarshorisonten och är en valfri utökning. Projektet får inte bero på den.

### 2.2 Databehandling

- `data/raw/`: originaldata per ticker, oförändrad.
- `data/processed/`: rensade priser, avkastningar, targets och features som Parquet.
- Ingen urskillningslös forward fill; den skapar artificiella nollavkastningar.
- Alla instrument handlas på amerikansk kalender. Datum valideras (saknade och extra datum per ticker rapporteras), därefter inner join på gemensamma handelsdagar.
- Datakvalitetskontroller: H ≥ max(O, C), L ≤ min(O, C), L > 0, inga dubbletter, inga orimliga hopp (t.ex. |r| > 25 % flaggas för manuell granskning).
- Rådata committas inte till det publika repot. Nedladdningsskriptet och metadata gör datan återskapbar.

Metadata som sparas vid varje nedladdning: datakälla, tidpunkt, tickers, datumintervall, parametrar, biblioteksversioner (yfinance, pandas) och SHA-256 per fil. Eftersom `auto_adjust=True` räknar om historiken när nya utdelningar sker, kan en senare nedladdning ge något andra värden; hasharna gör det synligt.

## 3. Matematiskt prediktionsproblem

Targetet är femdagars framtida realiserad varians för SPY, prognostiserad efter stängning dag t. Regressionsmodellerna tränas på log-skalan och utvärderas på variansskalan.

### 3.1 Avkastningar

```latex
r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)
```

P(t) är justerat stängningspris. Logavkastningar är additiva över tid, vilket gör att femdagarsvariansen kan skrivas som en summa.

### 3.2 Target

```latex
RV_{t,5} = \sum_{i=1}^{5} r_{t+i}^2, \qquad \sigma_{t,5} = \sqrt{\frac{252}{5}\,RV_{t,5}}
```

Variansen används för QLIKE och MSE; den annualiserade volatiliteten för presentation. Horisonten är fem *handelsdagar*, inte kalenderdagar. De sista fem raderna i datasetet saknar target och tas bort.

RV(t,5) är en brusig, väntevärdesriktig proxy för den latenta villkorliga variansen (under antagande om noll medelavkastning). Fem kvadrerade dagsavkastningar ger ett stort mätfel, vilket sätter ett tak för hur bra någon modell kan se ut. Det ska framgå i tolkningen av resultaten.

### 3.3 Log-skala och återtransformation

Regressionsmodeller (HAR, Ridge, XGBoost) tränas på z(t) = ln RV(t,5). Det minskar skevhet, gör prognoserna automatiskt positiva och minskar extremdagars dominans i träningsförlusten.

Eftersom exp är konvex ger exp(ẑ) en nedåtbiased prognos av väntevärdet (Jensens olikhet). Om log-residualerna är ungefär normala med varians s²:

```latex
\widehat{RV}_{t,5} = \exp\left(\hat z_t + \tfrac{1}{2}s^2\right)
```

Alternativet är Duans smearing-estimator: medelvärdet av exp(residualer). Båda skattas på **out-of-sample-residualer** från den inre valideringen, aldrig på in-sample-residualer (som underskattar spridningen) och aldrig på testdata. Korrektionen är viktig, eftersom QLIKE straffar systematisk underskattning hårt.

### 3.4 Informationsgräns

Alla features vid t får bara bero på data till och med stängning dag t. Det gäller rullande beräkningar, skalning, feature selection, hyperparametrar, Kalmanfiltrering (endast filtrerat tillstånd), FFT (endast bakåtblickande fönster), bias-korrektion och modellval. Kravet verifieras automatiskt med trunkeringstestet (10.2).

## 4. Tidsindelning och walk-forward-schema

Utvecklingsperioden är 2010–2019 och den slutliga testperioden 2020-01-01 till senaste datum (ca 1 700 handelsdagar). All modellutveckling, tuning och alla designval görs på utvecklingsperioden.

| Period | Datum | Användning |
| --- | --- | --- |
| Burn-in | Första 63 handelsdagarna 2010 | Initiering av rullande features, EWMA och Kalman. Ingår inte i träning. |
| Initial träning | Fram till 2014-12-31 | Första träningsfönstret (ca 5 år). |
| Validering | 2015-01-01 – 2019-12-31 | Walk-forward-prognoser för modellval, tuning och felsökning. |
| Slutligt test | 2020-01-01 – senaste datum | Körs en gång, efter pre-registrering (9.6). |

Testperioden innehåller covidkraschen 2020, björnmarknaden 2022 och tullchocken i april 2025, medan träningsdatan bara har måttligare stress (2011, 2015, 2018). Det är ett realistiskt och hårt out-of-sample-test. **Beslut:** testet startar 2020. Att flytta covid till utvecklingsdatan skulle ge modellerna en kris att lära av, men då prövas ingen modell på en kris den aldrig sett, vilket är den viktigaste frågan för riskhantering. Testet blir också ca 250 dagar längre. Covidens inverkan hanteras i stället genom robusthetsanalysen med och utan våren 2020 (9.5). Valideringsperioden innehåller ingen kris av covid-storlek, vilket är en känd begränsning att ta upp i tolkningen.

### 4.1 Walk-forward-mekanik

1. **Expanderande fönster.** Vid varje omträningsdatum t används alla tillgängliga rader före t.
2. **Omträning var 21:a handelsdag.** Mellan omträningar prognostiseras dagligen med fasta parametrar men uppdaterade features. GARCH-filtret och Kalmanfiltret uppdateras dagligen; bara parametrarna hålls fasta.
3. **Purge.** Raden s har ett target som beror på avkastningar till och med s+5. Vid omträning i t får rad s användas endast om s + 5 ≤ t. Det tar bort exakt de fem sista raderna före t.
4. **Inre validering.** För early stopping (XGBoost) och skattning av s² används de sista 252 purgade raderna i träningsfönstret som inre validering, med ett eget fem dagars purge-gap mot den inre träningsdelen.
5. **Ingen embargo efter testfönster.** Den behövs bara vid k-fold-liknande uppdelning där träningsdata kan ligga efter testdata, vilket aldrig sker här.

### 4.2 Vad "orörd testperiod" betyder

Under testkörningen fortsätter modellerna att tränas om med data före varje prognosursprung, även data från 2020 och framåt. Det är korrekt walk-forward. "Orörd" betyder att inga beslut (features, hyperparametrar, modellval, korrektioner) får fattas med ledning av testresultat. Hyperparametrar fryses när utvecklingsfasen är klar.

## 5. Exploratory Data Analysis

EDA görs på **utvecklingsperioden (2010–2019)** för allt som påverkar modellval. Testperioden får visas i rena beskrivande översiktsplottar (prisserier), men inga modellbeslut får bygga på den. Annars läcker testinformation in via designvalen.

Varje analys ska kopplas till ett modellbeslut:

| Analys | Vad den motiverar |
| --- | --- |
| Pris- och avkastningsserier, extrema händelser | Datakvalitet, val av testperiod, robusthetsanalys |
| Avkastningsfördelning, QQ-plot, kurtosis | Fat tails → log-skala, QLIKE, ev. Student-t i GARCH |
| ACF för r och r² (samt \|r\|) | Svag ACF i r men stark och långsam i r² → volatilitetsklustring → GARCH/EWMA/HAR |
| Rullande volatilitet 5/21/63 dagar | Flera tidsskalor → HAR-strukturen |
| Fördelning av RV och ln RV | Motiverar log-target |
| Asymmetri: korrelation mellan r(t) och framtida RV | Leverage-effekt → negativ halvvarians, GJR-GARCH |
| Korrelationer mellan tillgångar, rullande SPY–TLT | Motiverar marknadsfeatures |
| VIX mot efterföljande realiserad vol | Varianspremie → kalibrerad VIX-benchmark |
| ln(r² + ε) mot standardnormalens ln χ²₁ | Testar Kalmanobservationens antaganden |

Notebooken ska avslutas med en kort sammanfattning: vilka egenskaper datan har och vilka modellval de leder till.

## 6. Signalbehandling och feature engineering

Tre signalbehandlingsmetoder undersöks: EWMA, Kalmanfilter och FFT. Varje metod har en matematisk motivering och prövas empiriskt mot vad grundfeatures redan fångar.

### 6.1 EWMA

```latex
\sigma_t^2 = \lambda\,\sigma_{t-1}^2 + (1-\lambda)\,r_t^2, \qquad \lambda = 0.94
```

**Timing:** σ²(t) innehåller r(t) och är därför prognosen för dag t+1, gjord vid stängning t. **Initiering:** stickprovsvariansen över burn-in-perioden. Alternativa λ väljs endast på utvecklingsperioden.

EWMA är en IGARCH(1,1) utan konstantterm: variansen är en martingal, så alla stegprognoser är lika. Femdagarsprognosen är därmed 5·σ²(t).

### 6.2 Kalmanfilter (lokal nivå på log-varians)

```latex
h_t = h_{t-1} + w_t,\ w_t \sim (0, q) \qquad y_t = h_t + v_t,\ v_t \sim (0, \pi^2/2)
```

```latex
y_t = \ln(r_t^2 + \epsilon) + 1.2704
```

Om r(t) = exp(h(t)/2)·u(t) med u standardnormal gäller ln r² = h + ln u², där E\[ln u²\] ≈ −1.2704 och Var\[ln u²\] = π²/2. Det ger observationsekvationen. ln u² är dock kraftigt vänsterskev, så filtret är den bästa *linjära* skattaren (kvasi-ML enligt Harvey–Ruiz–Shephard 1994), inte den optimala. Med tjocksvansade u är konstanterna dessutom bara approximativa.

Implementationsval:

- **ε** = κ · medianen av r² i träningsfönstret, med κ = 0.01 som utgångspunkt; känsligheten för κ undersöks. ε beräknas aldrig på hela serien.
- **q** skattas per omträning genom att maximera den Gaussiska kvasi-likelihooden från prediktionsfelsuppdelningen (endimensionell optimering, eller ett rutnät över log q). Endast träningsdata.
- **Endast filtrerat tillstånd** h(t|t) används. Smoothed states får aldrig förekomma.

**Korrigering mot v1.0: Pₜ är ingen användbar feature.** I en tidsinvariant lokal-nivå-modell konvergerar Pₜ till ett konstant stationärt värde inom några tiotal steg, oberoende av data. Den bär alltså ingen information. Pₜ tas därför bort som feature. (Den blir informativ först med tidsvarierande brus eller flera observationskällor, vilket ligger i utökningarna.)

**Kalman jämfört med EWMA:** I stationärt läge är filtret exponentiell utjämning av y(t) med förstärkning K, alltså en EWMA med λ = 1 − K på ln r² i stället för r². Det ekvivalenta λ ska beräknas och rapporteras. Den ärliga ablationen är därför Kalman mot EWMA på log-skalan, inte bara mot vanlig EWMA. Om skillnaden försvinner är det ett resultat i sig: värdet ligger i log-transformen, inte i filtret. Implementationen verifieras på simulerad stokastisk-volatilitetsdata med känt h(t).

### 6.3 FFT-features

Per dag t: ta de senaste 63 värdena av x = ln(r² + ε), demeana, multiplicera med Hann-fönster och beräkna `rfft`. Låt P(k) = |X(k)|² för k = 1, …, 31 (DC uteslutet).

- **Lågfrekvent energikvot:** summan av P(k) för k = 1–3 (perioder ≥ 21 dagar) delat med summan för alla k.
- **Normerad spektral entropi:** −Σ p(k) ln p(k) / ln 31, där p(k) = P(k) / ΣP.

Log-transformen är huvudvarianten eftersom ett enskilt extremvärde i r² ger ett nästan platt spektrum och dominerar fönstret; råa r² körs som känslighetsanalys. Periodogrammet är en inkonsistent skattare (variansen minskar inte med fönsterlängden), och spektrumet bär samma information som autokovariansen i fönstret (Wiener–Khinchin). Demeaningen tar bort nivån, så FFT-features mäter *form*, inte nivå, vilket är precis det som ska prövas. Vi antar inga stabila cykler.

### 6.4 Featuregrupper

| Grupp | Features | Status |
| --- | --- | --- |
| Bas | ln RV dag (r² + ε), ln RV vecka (5 d), ln RV månad (22 d), ln RV 63 d, negativ halvvarians 5 d, r(t) för SPY, ln EWMA-varians | Kärna |
| VIX | ln((VIX/100)²·5/252), Δ ln VIX | Kärna |
| Marknad | \|r\| för QQQ, IWM, TLT, GLD; rullande 22 d korrelation SPY–TLT; ln(volym / 22 d medelvolym) för SPY | Kärna |
| Kalman | Filtrerad h(t\|t) | Kärna |
| FFT | Lågfrekvent energikvot, spektral entropi | Kärna |
| Range | Parkinson, Garman–Klass, Rogers–Satchell (5 d snitt, log) | Valfri |

Månadsfönstret är 22 dagar i alla features, för konsekvens med HAR. Range-estimatorer fångar endast intradagsrörelse (inte överslagsgap mellan stängning och öppning), vilket ska nämnas om de används. Skalning (standardisering för Ridge) anpassas per omträning på träningsfönstret.

## 7. Modeller

Alla modeller prognostiserar samma storhet, RV(t,5) för SPY på variansskalan, med samma prognosursprung och samma walk-forward-schema.

| Modell | Prognos av RV(t,5) | Skattas på |
| --- | --- | --- |
| Naiv konstant | Medelvärdet av RV(·,5) i träningsfönstret | Nivå |
| Historisk vol | 5 · medelvärdet av r² över de senaste 22 dagarna | Ingen skattning |
| EWMA | 5 · σ²(t), λ = 0.94 | Ingen skattning |
| GARCH(1,1) | Summan av 1–5-stegsprognoserna | Dagsavkastningar (ML) |
| VIX rå | (VIX/100)² · 5/252 | Ingen skattning |
| VIX kalibrerad | log-regression av RV på VIX-variansen | Log-skala (OLS) |
| log-HAR | Se 7.3 | Log-skala (OLS) |
| HAR+VIX | log-HAR + VIX-variansen | Log-skala (OLS) |
| Ridge | Utökade featuregrupper | Log-skala |
| XGBoost | Featuregrupper enligt avsnitt 8 | Log-skala |

Alla log-skalemodeller återtransformeras med bias-korrektion enligt 3.3.

### 7.1 Enkla benchmarks

Den naiva konstanten finns för att H1 ska kunna prövas: en modell som inte slår den har ingen prognosförmåga. Historisk vol och EWMA har inga skattade parametrar och är därför fria från överanpassning.

### 7.2 GARCH(1,1)

```latex
\sigma_t^2 = \omega + \alpha\,\epsilon_{t-1}^2 + \beta\,\sigma_{t-1}^2, \qquad \widehat{RV}_{t,5} = \sum_{i=1}^{5}\hat\sigma^2_{t+i\mid t}
```

Implementeras med `arch`. Avkastningarna multipliceras med 100 för numerisk stabilitet (och prognosen delas med 100²). Medelvärdesekvationen sätts till noll, eftersom dagliga medelavkastningar är försumbara jämfört med volatiliteten och annars bara tillför skattningsbrus. Normalfördelade innovationer. Parametrar skattas om var 21:a dag på expanderande fönster; däremellan uppdateras σ² dagligen med fasta parametrar. Eftersom GARCH är medelvärdesåtergående (α + β < 1) är femdagarsprognosen inte 5 gånger endagsprognosen.

### 7.3 log-HAR

```latex
\ln RV_{t,5} = \beta_0 + \beta_d \ln RV^{(d)}_t + \beta_w \ln RV^{(w)}_t + \beta_m \ln RV^{(m)}_t + e_t
```

RV^(d) = r²(t) + ε, RV^(w) = medel av r² över 5 dagar och RV^(m) över 22 dagar. Log-varianten är primär eftersom ML-modellerna tränas på samma skala, vilket gör jämförelsen rättvis. Nivå-HAR redovisas som sekundär variant. Den dagliga komponenten är mycket brusig när den bygger på en enda kvadrerad avkastning; det kan motivera range-estimatorer i en senare version. HAR är Corsis (2009) idé anpassad till femdagarshorisont, inte originalspecifikationen.

Med tre regressorer och \~1 300+ observationer ger OLS och Ridge i praktiken samma modell, så v1.0:s separata "HAR/Ridge med basfeatures" stryks.

### 7.4 Ridge

Tolkbar linjär ML-baslinje på flera featuregrupper (Bas + VIX + Marknad). Features standardiseras med träningsfönstrets medel och standardavvikelse. α väljs på den inre valideringen. Koefficienterna redovisas, vilket ger en tolkbar jämförelse med XGBoost.

### 7.5 XGBoost

Huvudsaklig ML-modell, tränad på ln RV(t,5) med kvadratisk förlust. Med ca 1 300–4 000 träningsobservationer och starkt autokorrelerade targets är effektiv datamängd liten, så överanpassning motverkas med:

- Grunda träd (max\_depth 2–4), låg inlärningstakt (ca 0.03).
- Early stopping på den inre valideringen.
- Subsampling av rader och kolumner (ca 0.8), högt min\_child\_weight, L2-regularisering.
- Ett litet hyperparameterrutnät (högst ca 20 kombinationer), valt en gång på utvecklingsperioden och därefter fruset.
- Fasta seeds.

En egen QLIKE-objective ligger i utökningarna.

### 7.6 LSTM

Ingår inte i v1.0. Om det görs senare är det ett explorativt experiment, inte en framgångsfaktor.

## 8. Experimentdesign och ablation

Fyra förregistrerade huvudjämförelser besvarar H2–H5; allt annat redovisas som sekundärt eller explorativt. Det begränsar risken att hitta en "vinnare" genom att pröva många kombinationer.

### 8.1 Konfigurationer på testperioden

Referensmängden "ref" = Bas + VIX + Marknad.

| Kod | Modell | Features | Roll |
| --- | --- | --- | --- |
| B0–B7 | Naiv, historisk vol, EWMA, GARCH, VIX rå, VIX kalibrerad, log-HAR, HAR+VIX | Enligt avsnitt 7 | Benchmarks (H1, H2) |
| R1 | Ridge | ref | Linjär ML |
| R2 | Ridge | ref + Kalman + FFT | Skiljer feature- från modelleffekt |
| X1 | XGBoost | Bas | ML med bara historisk RV |
| X2 | XGBoost | ref | ML-referens (H3) |
| X3 | XGBoost | ref + Kalman | H4 |
| X4 | XGBoost | ref + FFT | H5 |
| X5 | XGBoost | ref + Kalman + FFT | Fullständig modell |

Totalt 15 konfigurationer. Kalman mot log-EWMA (6.2) körs som en separat diagnostik på utvecklingsperioden.

### 8.2 Förregistrerade huvudjämförelser

Primär förlust är QLIKE. Diebold–Mariano-test (avsnitt 9.3), Holm-korrigerade över de fyra jämförelserna.

1. **P1 (H2):** HAR+VIX mot log-HAR.
2. **P2 (H3):** X2 mot HAR+VIX.
3. **P3 (H4):** X3 mot X2.
4. **P4 (H5):** X4 mot X2.

Sekundärt: varje benchmark mot den naiva konstanten (H1), X2 mot R1 (effekt av icke-linjäritet med samma features), R2 mot R1, X5 mot X2.

### 8.3 Rättvisekrav

- XGBoost har alltid HAR-features i Bas, så den har minst samma information som HAR.
- Alla modeller har samma prognosursprung, samma purge och samma omträningsfrekvens.
- Antalet hyperparameterkombinationer som prövas per modell dokumenteras.

Leave-one-group-out på X5 och en fullständig faktoriell design är valfria.

## 9. Utvärdering och statistisk analys

QLIKE och MSE på variansskalan är primära mått eftersom de rangordnar modeller korrekt även när RV är en brusig proxy för sann varians (Patton 2011). MAE och RMSE på volatilitetsskalan redovisas för läsbarhet men avgör inga slutsatser.

### 9.1 Mått

```latex
L_{QLIKE}(y,\hat y) = \frac{y}{\hat y} - \ln\frac{y}{\hat y} - 1, \qquad L_{MSE}(y,\hat y) = (y-\hat y)^2
```

y = RV(t,5) och ŷ = prognostiserad varians, båda strikt positiva. QLIKE är noll vid ŷ = y, asymmetrisk (underskattning straffas hårdare) och skalinvariant.

| Mått | Skala | Status | Kommentar |
| --- | --- | --- | --- |
| QLIKE | Varians | Primärt | Robust för brusig proxy; används i DM-testen |
| MSE | Varians | Primärt | Robust men domineras av extremperioder |
| RMSE | Annualiserad vol | Sekundärt | Intuitiv enhet (procentenheter vol) |
| MAE | Annualiserad vol | Sekundärt | Inte robust enligt Patton (2011) |
| Mincer–Zarnowitz | Varians | Sekundärt | Regression y = a + b·ŷ; kalibrering (a = 0, b = 1) |

### 9.2 Observationernas beroende

Testperioden har ca 1 700 dagliga prognoser, men femdagarstargets överlappar. Det motsvarar bara ca 340 icke-överlappande femdagarsperioder, och volatiliteten är dessutom autokorrelerad över längre tid. Standardfel som antar oberoende är därför för små.

### 9.3 Diebold–Mariano

Förlustdifferensen d(t) = L(modell A) − L(modell B) har MA(4)-struktur under nollhypotesen på grund av överlappet. Variansen skattas med Newey–West (Bartlett-kärna) med minst 4 laggar. Harvey–Leybourne–Newbold-korrektionen tillämpas och teststatistikan jämförs mot t-fördelningen med T − 1 frihetsgrader. Holm-korrigering över de fyra huvudjämförelserna. Testet implementeras själv (inte via färdigt paket) och verifieras mot simulerade fall med känd nollhypotes.

Valfritt: blockbootstrap av förlustdifferenser och Model Confidence Set.

### 9.4 Regimanalys

Regimer definieras med information känd vid t, aldrig med framtida RV (det betingar på utfallet och får alla modeller att se systematiskt sämre ut i "hög vol"). Två definitioner:

- VIX(t) i tre nivåer med fasta trösklar valda på utvecklingsperioden (t.ex. dess 33:e och 67:e percentil).
- 22-dagars trailing RV som percentil mot sin egen expanderande historik.

QLIKE redovisas per regim för alla konfigurationer.

### 9.5 Robusthet

- Resultat med och utan 2020-02-20 – 2020-05-29 (perioden tas aldrig bort ur huvudresultatet).
- VIX laggad en dag (tidsstämpelfrågan, 2.1).
- Känslighet för λ (EWMA), κ (Kalmanepsilon) och omträningsfrekvens (21 mot 63 dagar).
- Stabilitet i feature importance (permutation importance) över omträningar.
- Resultat per kalenderår.

### 9.6 Pre-registrering

Innan testkörningen committas `PREREGISTRATION.md` med hypoteserna, de 15 konfigurationerna, frysta hyperparametrar, primärt mått och de fyra huvudjämförelserna. Commiten taggas (t.ex. `v1.1-prereg`), så att tidsordningen syns i git-historiken. Avvikelser efter testet redovisas öppet.

## 10. Automatiska tester

Trunkeringstestet är det viktigaste testet i projektet, eftersom det fångar nästan all look-ahead-bias automatiskt. Varje test skrivs i samma fas som koden det testar.

| # | Test | Vad som verifieras | Fas |
| --- | --- | --- | --- |
| 10.1 | Target | RV(t,5) mot handräknat exempel; sista fem raderna saknar target; annualisering | 2 |
| 10.2 | Trunkering | Varje feature beräknad på data\[:t+1\] är identisk med samma feature vid t beräknad på hela serien, för många slumpade t | 2, och för varje ny feature |
| 10.3 | Walk-forward | Träning före test; s + 5 ≤ t för alla träningsrader; inre validering purgad; inga dubbla prognoser | 2 |
| 10.4 | QLIKE | Noll vid ŷ = y, positiv annars, skalinvariant, fel vid icke-positiva värden | 2 |
| 10.5 | EWMA | Rekursionen mot explicit viktad summa | 3 |
| 10.6 | GARCH | Femstegsprognosen mot sluten form ω, α, β; konvergens mot ovillkorlig varians | 3 |
| 10.7 | Bias-korrektion | På simulerad lognormal data ger korrigerad prognos rätt väntevärde | 4 |
| 10.8 | Kalman | På simulerad SV-data spårar h(t\|t) sanningen; stationärt K matchar teoretiskt värde | 5 |
| 10.9 | FFT | Ren sinus ger topp i rätt bin; Parsevals relation; entropi = 1 för vitt brus i gränsen | 5 |
| 10.10 | Diebold–Mariano | Korrekt storlek (andelen förkastningar ≈ 5 %) under simulerad nollhypotes | 6 |
| 10.11 | Data | Datakvalitetskontrollerna i 2.2 | 1 |

Fasta seeds överallt där slump förekommer. Testerna körs med `pytest` lokalt och via GitHub Actions vid varje push.

## 11. Teknisk arkitektur

All beräkning sker i paketet under `src/`, styrd av skript och en YAML-config; notebooks läser sparade resultat och gör figurer. Då går hela projektet att återskapa med ett par kommandon, oberoende av notebookernas körordning.

```text
financial-volatility-forecasting/
├── configs/
│   └── default.yaml            # datum, tickers, fönster, hyperparametrar, seeds
├── data/                       # i .gitignore (utom en README om hur data skapas)
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_benchmarks.ipynb
│   ├── 03_signal_processing.ipynb
│   └── 04_results.ipynb
├── scripts/
│   ├── download_data.py
│   ├── build_features.py
│   └── run_experiments.py
├── src/volforecast/
│   ├── data/          download.py, preprocessing.py, quality.py
│   ├── features/      targets.py, realized.py, ewma.py, kalman.py, fourier.py, market.py
│   ├── models/        benchmarks.py, garch.py, har.py, ridge.py, xgb.py, base.py
│   ├── evaluation/    metrics.py, walk_forward.py, dm_test.py, regimes.py
│   └── utils/         config.py, io.py
├── tests/
├── results/
│   ├── forecasts/     # alla prognoser per konfiguration, Parquet
│   ├── metrics/
│   └── figures/
├── PREREGISTRATION.md
├── pyproject.toml
├── README.md
└── .github/workflows/ci.yml
```

Principer:

- **Gemensamt modellgränssnitt** (`base.py`): `fit(train)` och `predict(origin)` som returnerar variansprognos. Då kan walk-forward-motorn köra alla modeller likadant.
- **Spara alla prognoser**, inte bara måtten. Alla mått, tester och figurer beräknas därefter från de sparade prognoserna.
- **Python 3.11 eller 3.12**, beroenden i `pyproject.toml` med versionsgolv, plus en låst miljö (t.ex. `requirements-lock.txt`) för exakt reproduktion.
- **Verktyg:** `pytest`, `ruff`, GitHub Actions. Paketnamnet `volforecast` är kortare att importera än `financial_volatility`.
- **Engelska** i kod, docstrings, commits och README.

Bibliotek: pandas, numpy, scipy, statsmodels, scikit-learn, xgboost, arch, yfinance, pyarrow, matplotlib, pyyaml, jupyter. Seaborn är valfritt.

## 12. Genomförandeplan

Kärnan uppskattas till 140–200 timmar, alltså ungefär 4–5 månader med 8–10 timmar i veckan vid sidan av studierna. Repot ska vara visningsbart redan efter fas 3, så att det kan användas i ansökningar innan allt är klart.

| Fas | Innehåll (kärna) | Grind för att gå vidare | Tid (h) |
| --- | --- | --- | --- |
| 1. Data och EDA | Repo, miljö, CI-skelett, nedladdning med metadata, kvalitetskontroller, avkastningar, EDA på 2010–2019 | Datatester gröna; EDA-sammanfattning skriven | 20–30 |
| 2. Ramverk | Target, log-target, mått, walk-forward med purge och inre validering, modellgränssnitt | Tester 10.1–10.4 gröna, inkl. trunkeringstest | 15–25 |
| 3. Benchmarks | Naiv, historisk vol, EWMA, GARCH, VIX rå och kalibrerad, log-HAR, HAR+VIX på valideringsperioden | Rimliga resultat; README-utkast → **visningsbar milstolpe** | 20–30 |
| 4. ML | Bias-korrektion, Ridge, XGBoost (X1, X2), tuning, överanpassningsdiagnostik | Hyperparametrar frysta | 20–30 |
| 5. Signalbehandling | Kalman (inkl. SV-simulering och jämförelse med log-EWMA), FFT, X3–X5, R2 | Tester 10.8–10.9 gröna | 25–40 |
| 6. Test och analys | Pre-registrering, en testkörning, DM-test, regim- och robusthetsanalys | Resultat sparade och taggade | 20–30 |
| 7. Dokumentation | README med metod, resultat och begränsningar, figurer, reproducerbarhetsinstruktioner | Ren klon + dokumenterade kommandon återskapar allt | 15–20 |

Valfria tillägg om tid finns, i föreslagen ordning: range-gruppen, VIX9D, leave-one-group-out, GJR-GARCH med Student-t, blockbootstrap och Model Confidence Set.

**Är omfattningen rimlig?** Ja, för målet: projektet visar hela kedjan från problemformulering till statistiskt prövade slutsatser, vilket är det som skiljer det från typiska studentprojekt. Den största risken är inte för lite innehåll utan att faserna 5–6 aldrig blir klara. Därför är grindarna och den visningsbara milstolpen efter fas 3 viktigare än antalet modeller.

## 13. Avgränsningar och framtida utökningar

Följande ingår inte i v1.1 och kräver en dokumenterad motivering för att läggas till:

- LSTM och annan djupinlärning.
- AR(1)-tillstånd i Kalmanfiltret och sensorfusion (ln r², ln VIX², range-estimatorer som observationer av samma latenta tillstånd). Det är den mest intressanta utökningen för en ingenjörsprofil, eftersom Pₜ då blir informativ.
- Egen QLIKE-objective i XGBoost (gradient 1 − y·e^(−f), hessian y·e^(−f)).
- Welch, multitaper och wavelets.
- Poolning av SPY, QQQ och IWM i en gemensam modell.
- Intradagsdata och äkta realiserad varians från högfrekvensdata.
- Tillämpningar: volatilitetsmålstyrd portfölj eller VaR-backtest med prognoserna.
- Tradingstrategier och transaktionskostnader.

## 14. Arbetsprinciper och samarbete med AI

AI-verktyg (Claude, ChatGPT) används som tekniska assistenter och kritiska granskare, inte som ersättning för förståelse. Varje viktig implementation ska kunna förklaras och försvaras utan AI.

Vid varje tekniskt förslag besvaras:

1. Vilket problem löser metoden, och varför är den relevant här?
2. Vilka matematiska och statistiska antaganden görs?
3. Vilka begränsningar och felmoder finns?
4. Finns risk för leakage eller look-ahead bias?
5. Hur testas implementationen?
6. Hur avgör vi empiriskt om metoden tillför något?

Kod utvecklas stegvis. Varje modul ska användaren kunna läsa, felsöka och skriva om själv. AI-assistenter ska säga emot när en metod är överflödig, tveksam eller för komplicerad.

## 15. Definition of Done – v1.1

Projektet är klart när en ren klon av repot, med dokumenterade kommandon, återskapar alla resultat och README besvarar forskningsfrågan ärligt.

- [ ] Data för alla sex instrument hämtas med metadata och kvalitetskontroller.
- [ ] EDA på utvecklingsperioden är klar och motiverar modellvalen.
- [ ] Target, log-target och bias-korrektion är implementerade och testade.
- [ ] Walk-forward med purge och inre validering är implementerad och testad.
- [ ] Trunkeringstestet täcker alla features.
- [ ] Benchmarks B0–B7 är implementerade.
- [ ] Ridge (R1, R2) och XGBoost (X1–X5) är implementerade.
- [ ] Kalman är verifierat på simulerad data och jämfört med log-EWMA.
- [ ] FFT-features är implementerade och testade.
- [ ] Pre-registreringen är committad och taggad före testkörningen.
- [ ] QLIKE, MSE, RMSE och MAE redovisas för alla konfigurationer.
- [ ] De fyra huvudjämförelserna är prövade med DM-test och Holm-korrigering.
- [ ] Regim- och robusthetsanalys är genomförd.
- [ ] CI kör tester och linting vid varje push.
- [ ] README beskriver fråga, data, metod, resultat, begränsningar och reproduktion.

### Huvudprincip

Framgång betyder inte att en ML-modell slår alla benchmarks. Framgång betyder ett tydligt formulerat problem, rättvisa jämförelser, inga metodfel och välgrundade slutsatser, även när de är negativa. Version 1.1 är låst; ändringar loggas i tabellen överst med motivering.
