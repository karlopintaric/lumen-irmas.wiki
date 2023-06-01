# **Tehnička dokumentacija** 

## 1. Uvod
Ovaj projekt rađen je u sklopu LUMEN Data Science natjecanja 2023. godine. Cilj projekta bila je izrada modela koji predviđa sve instrumente prisutne u kratkom isječku zvuka. Za izradu navedenog modela predviđeno je bilo korištenje IRMAS skupa podataka koji sadrži anotirane audio zapise u WAV formatu.

## 2. Organizacija
### 2.1 Organizacija i struktura projekta
Ovaj projekt slijedi faze CRISP-DM modela s prilagodbama na navedeni problem. Svakom članu tima određeni su zadaci s obzirom na njihove mogućnosti i znanje. Definirani su ciljevi konačne aplikacije:
* Jednostavno korisničko sučelje
* Mogućnost „izrezivanja“ željenog isječka audio zapisa
* Mogućnost predviđanja na više audio zapisa istovremeno
* Odabir bržeg ili sporijeg modela s obzirom na željenu točnost klasifikacije
* Dostupnost aplikacije na svim platformama ili webu

### 2.2 Organizacija koda
Za pisanje koda korišteni su VS Code i Jupyter notebook, a za lakše dijeljenje koda među članovima tima korišten je Github repozitorij. Ukoliko smo imali problema tijekom projekta, tražena su rješenja na Stack Overflow ili je zatražena pomoć ChatGPT-a. Modeli su trenirani na sljedećim platformama: Google Collab, Kaggle, Vast<no>.ai, Bioimage ANalysis Desktop (BAND), vlastito desktop računalo.

### 2.3 Organizacija podataka
Podaci su spremljeni lokalno na računalo svakog člana te na Google Driveu u obliku zip datoteke. Prije treniranja podaci su bili dekompresirani. 


### 2.4 Train - validation - test split
Uobičajena je praksa u data science projektima koristiti trostruku podjelu podataka u train/validation/test. Na skupu za treniranje optimiziramo parametre, na validacijskom hiperparametre, dok nam testni skup služi za objektivnu procjenu modela na još neviđenim podacima. U ovom projektu testni skup je dobiven iz već unaprijed određenog validacijskog skupa. Pokušala se zadržati približno ista distribucija labela, a pazilo se da svi dijelovi koji pripadaju istoj pjesmi budu samo u jednom skupu podataka. Za to je korištena klasa StratifiedGroupKFold iz scikit-learn biblioteke. Dobivena imena isječaka koji pripradaju testnom skupu su zatim spremljena u tekstualnu datoteku. 

### 2.5 Praćenje eksperimenata
Za praćenje eksperimenata korišten je servis Weights & Biases (wandb). Tijekom treniranja zabilježene su vrijednosti stope učenja, vrijednost lossa nakon svakog batcha te prosječne vrijednosti lossa u epochi.

### 2.6 Treniranje i konfiguracija eksperimenata
Zbog velikog broja parametara za konfigurirati odlučeno je da će se koristiti config datoteka koja će se posebno definirati van skripte za treniranje. Konfiguracijska je datoteka je u YAML formatu koji  je sličan Pythonu po tome što koristi indentacije umjesto vitičastih zagrada. Nastojala se omogućiti modularnost eksperimenata pa je tako moguće dodavati nazive augmentacija, loss functiona, transformacija te metrika definiranih u njihovim modulima. Primjerice ako se želi dodati metrika za evaluaciju, potrebno ju je definirati u `modeling/metrics.py` te dodati njezin naziv u listu pod metrics u config.yaml. Konfiguracija je također strukturirana kako bi se mogla koristiti za sweepove uz minimalne promjene.

<img src="https://user-images.githubusercontent.com/96391450/236301861-8106da73-d419-4b25-8501-0d5f94482318.png" height="40%" width="40%" title="config"/>
                    
Slika 1. _Config datoteka_

### 2.7 Optimizacija hiperparametara
Najbolji hiperparametri odabrani su pomoću wandb sweepova. U sweepu je korištena tehnika bayesian optimization koja ne odabire hiperparametre nasumično, nego ih odabire tako da pokušava pronaći minimum definirane metrike. Zbog limitiranih resursa, sweep je pokrenut dva puta i to sa 25 iteracija te je korišten samo jedan procesirani skup podataka. U svakom sweepu je korištena druga loss funnkcija. Metrika koja je praćena je bila mean average precision.

<img src="https://user-images.githubusercontent.com/96391450/236306311-0a31f2ac-1bd0-4c92-aa20-847538e45c72.png" height="100%" width="100%"/>

Slika 2. _Wandb sweep sučelje_

## 3. Aplikacija

Kako bi se trenirani model mogao što lakše koristiti, izrađena je aplikacija koju je moguće koristiti u pregledniku. Za izradu frontenda aplikacije korištena je streamlit biblioteka, dok backend čini REST API izrađen u FastAPI-ju. Aplikacija je deployana na Docker za što lakši pristup korisnicima, no moguće ju je pokrenuti i bez dockera, nakon instalacije potrebnih dependencija.

![image](https://user-images.githubusercontent.com/96391450/236310238-111fc619-01e3-45ff-8e21-426ab22fa5c7.png)
Slika 3. _Sučelje aplikacije_

### 3.1 Pokretanje aplikacije   
**Pokretanje pomoću dockera**   

 1. Pokrenite Docker Engine
 2. Otvorite konzolu te navigirajte do *root* direktorija projekta (tamo gdje se nalazi `docker-compose.yaml`
 3. Upišite u konzolu `docker compose up`
 4. Prvo pokretanje će trajati nekoliko minuta
 5. Upišite u preglednik `localhost:8501`

**Pokretanje bez dockera**    

 1. Kreirajte novi Python environment pomoću komande `conda  create  -n  lumen-env  python=3.9`
 2. Aktivirajte environment sa `conda activate lumen-env`
 3. Navigirajte do *root* direktorija projekta (tamo gdje se nalazi `setup.py`
4. Upišite u konzolu `pip install .[user]`
5. Pokrenite aplikaciju sa komandom `python run.py`
6. Za ponovno pokretanje aplikacije potrebno je samo ponoviti 5. korak
### 3.2 Korištenje aplikacije
Nakon uspješnog pokretanje aplikacije trebao bi se automatski otvoriti preglednik. Ukoliko to nije slučaj, potrebno je kliknuti na adresu koja je prikazana na konzoli ako je aplikacija pokrenuta bez Dockera. U slučaju korištenja Dockera potrebno je otići na adresu: [`localhost:8501`](http://localhost:8501).

![image](https://user-images.githubusercontent.com/96391450/236311238-4adf85a0-04e4-4a49-ba21-d144db1deac5.png)

Slika 4. _Konzola s adresom aplikacije_

Aplikacija omogućava upload audio datoteke u WAV formatu pritiskom na sljedeći gumb:

![image](https://user-images.githubusercontent.com/96391450/236311562-fbc8d3b2-8426-4bfe-bd37-b1c16f8fa170.png)

Slika 5. _Upload widget_

Nakon uploadanja datoteke, za dobivanje predikcije, potrebno je kliknuti na gumb _Predict_. Aplikacija će kroz nekoliko sekundi prikazati predikciju. Moguće je preuzeti predikcije u JSON formatu.

![image](https://user-images.githubusercontent.com/96391450/236312110-f679b94f-def7-43bb-9d05-403f85a0ab43.png)

Slika 6. _Prikaz predikacija te gumb za preuzimanje u JSON formatu_

### 3.3 Dodatne mogućnosti   
**Odabir modela**    
Pritiskom na strelicu koja se nalazi gore lijevo dobije se dodatni izbornik sa postavkama. U postavkama je trenutno jedino moguće odabrati koji model želite koristiti. Dostupna su dva modela: spori model koji je točniji te brzi model koji je manje točan.

![image](https://user-images.githubusercontent.com/96391450/236312741-878c0e87-b683-4085-bdc1-92064ef6d7ea.png)

Slika 7. _Postavke_

**Izrezivanje željenog segmenta**     
Aplikacija omogućava izrezivanje segmenta audio zapisa za koji želite saznati koji instrumenti sviraju. Ova značajka je dostupna ako se uploada samo jedna datoteka. Potrebno je kliknuti na kvačicu pokraj _Cut audio_. Time se otvara izbornik gdje je moguće unijeti vrijeme početka i završetka željenog segmenta. Nakon unosa vremena, željeni je segment moguće i poslušati.

![image](https://user-images.githubusercontent.com/96391450/236313845-3f488210-dc59-4b6d-bc61-1c17ab119eb9.png)

Slika 8. _Izrezivanje zvuka_

**Predikcija na više datoteka istovremeno**    
Moguće je uploadati i više datoteka istovremeno. Broj uploadanih datoteka prikazan je ispod audio playera. Preslušati je moguće samo prvu datoteku koja je prenesena.

![image](https://user-images.githubusercontent.com/96391450/236314141-1317a18f-ca9e-4b85-a020-b70261f3dc1c.png)

Slika 9. _Uploadanje više zapisa_

Klikom na _Predict_ vrši se predikcija na svim datotekama.

![image](https://user-images.githubusercontent.com/96391450/236314637-fad0e60e-0f74-441d-9e4e-376f4c1457b2.png)

Slika 10. _Učitavanje predikcija za više datoteka_

### 3.4 API i backend
Streamlit aplikacija komunicira s modelom preko Rest API-ja razvijenog u FastAPI-ju. Prilikom pokretanja backenda učitavaju se oba modela te nakon učitavanja API je spreman za primanje requestova. Definirana su dva endpointa: /health-check i /predict. Health check endpoint služi kako bi frontend provjerio da li je API pokrenut. Ukoliko nakon pola minuta ne dobije odgovor, sučelje prestaje s radom te je potrebno ponovno osvježiti stranicu. Predikacija se vrši pomoću /predict endpointa. Sučelje šalje POST request sa audio datotekom i odabranim modelom, a API vraća odgovor u JSON formatu u obliku `"filename":{predikcije...}`. Dokumentaciji API-ja moguće je pristupiti na `http://localhost:8000/docs`.

![image](https://user-images.githubusercontent.com/96391450/236318368-e69d6298-27e6-4aa4-9084-217d1e163a1d.png)


Slika 11. _API dokumentacija_

