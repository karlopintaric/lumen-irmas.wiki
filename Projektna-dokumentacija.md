# **Projektna dokumentacija** 

## Sadržaj
-   [1. Uvod](#uvod)
-   [2. Razumijevanje podataka](#razumijevanje-podataka)
-   [3. Odabir modela i priprema podataka](#odabir-modela-i-priprema-podataka)
-   [4. Modeliranje](#modeliranje)
-   [5. Evaluacija](#evaluacija)
-   [6. Primjena rezultata](#primjena-rezultata)
-   [7. Zaključak i zahvala](#zaključak-i-zahvala)

## 1. Uvod  

Ovaj projekt rađen je u sklopu LUMEN Data Science natjecanje 2023. godine. Cilj projekta bila je izrada modela koji predviđa sve instrumente prisutne u isječku zvuka. Za izradu navedenog modela predviđeno je bilo korištenje IRMAS skupa podataka, koji sadrži anotirane audio zapise u WAV formatu.

### 1.1 Opis i razumijevanje problema

S obzirom na navedeni zadatak predviđanja svih instrumenta u audio zapisu,  problem možemo svrstati u klasifikacijski zadatak, točnije u multi-label klasifikaciju. Multi-label klasifikacija je klasifikacija u kojoj neki podatak možemo svrstati u nekoliko kategorija, odnosno jedan uzorak može sadržavati više labela.
  
Audio zapis može sadržavati jedan ili više od sljedećih instrumenata: violončelo, klarinet, flauta, akustična gitara, električna gitara, orgulje, klavir, saksofon, truba, violina i ljudski pjevački glas. Iz ovoga vidimo da nam je cilj razlikovati i detektirati 4 žičana instrumenta, od kojih su 2 gudačka, 4 puhača instrumenta, 2 instrumenta s tipkama te ljudski glas što ukupno čini 11 instrumenata. Prisutnost više instrumenata iz istih kategorija otežat će njihovo razlikovanje.
  
Podaci u IRMAS skupu podataka su samo isječci nekog većeg audio zapisa, stoga predviđanje instrumenata na čitavoj pjesmi je izvan domene skupa podataka. Radi te činjenice korisniku aplikacije će se morati omogućiti da odabere dio pjesme za koji želi znati koji su instrumenti prisutni.
   
Aplikacija mora omogućiti krajnjem korisniku analizu većeg broja pjesama radi mogućnosti sortiranje vlastite zbirke pjesama na temelju instrumenta. Ako se ovakav zadatak primjeni model s desetine milijuna parametara proces će biti spor i zahtjevan, stoga bi bilo poželjno omogućiti korisniku odabir bržeg, no manje točnog modela. Isto vrijedi i za servise poput Spotify koji sadrže milijune pjesama.

<div style="page-break-after: always;"></div>

## 2. Razumijevanje podataka
Skup podataka je podijeljen na podatke za treniranje i validaciju. Svaki audio zapis je u WAV formatu.

[<img src="https://www.upf.edu/documents/8071534/8202271/IRMAS_0.png/ed05fe11-423a-9fc5-59a2-f6459c528981?t=1491914439723" width=100>](https://www.upf.edu/web/mtg/irmas)   
      
Slika 1. *IRMAS skup podataka*

### 2.1 Podaci za treniranje
Podaci za treniranje sastoje se od 6705 audio isječaka. Svaki od tih isječaka traje 3 sekunde, sadrži dva kanala te ima frekvenciju uzorkovanja od 44.1 kHz. Audio zapisi su podijeljeni u 11 mapa koje u nazivu sadrže labele, odnosno instrumente koji sviraju u tom isječku. Svakom isječku pripada samo jedan instrument. 


Tablica 1. _Deskriptivna statistika numeričkih varijabli_
|       |   pitch |     bpm |   onset | sample_rate | duration | channels | label_count |
|------:|--------:|--------:|--------:|------------:|---------:|---------:|------------:|
| count | 6651.00 | 6691.00 | 6705.00 | 6705.0      | 6.70e+03 | 6705.0   | 6705.0      |
|  mean | 4.94    | 125.03  | 0.06    | 44100.0     | 3.00e+00 | 2.0      | 1.0         |
|  std  | 0.65    | 35.88   | 0.09    | 0.0         | 4.44e-16 | 0.0      | 0.0         |
|  min  | 4.18    | 24.15   | 0.03    | 44100.0     | 3.00e+00 | 2.0      | 1.0         |
|  50%  | 4.70    | 120.19  | 0.03    | 44100.0     | 3.00e+00 | 2.0      | 1.0         |
|  max  | 7.56    | 304.00  | 2.37    | 44100.0     | 3.00e+00 | 2.0      | 1.0         |



Najviše je uzoraka (11.6%) za label „voi“ što označava ljudski glas, dok je najmanje (5.8%) za „cel“ što označava violončelo. Prosječno je za svaki instrument 610 uzoraka.

![train_inst](https://user-images.githubusercontent.com/96391450/236401732-bd570ff4-6f79-47eb-96c1-e7c98cc0d58a.png)
Slika 2. *Prikaz udjela instrumenata u skupu za treniranje*

U nazivu datoteku osim labela možemo pronaći i žanr glazbe (country-folk[cou_fol]), classical ([cla]), pop-rock ([pop-roc]), latin-soul ([lat-sou])) te prisutnost ([dru])  odnosno odsutnost ([nod])  bubnjeva. Iz naziva je također vidljivo da nazivi sadrže i broj isječka dok je dio prije broja puni naziv zapisa iz kojeg je isječak. Nakon što se makne broj, možemo dobiti ukupan broj unikatnih zapisa. U podacima za treniranje nalazi se 2273 zapisa glazbe iz kojih su dobiveni isječci.

Tablica 2. *Deskriptivna statistika kategorijskih varijabli*
|        |                                              path |             fname |      song_name | inst |
|-------:|--------------------------------------------------:|------------------:|---------------:|-----:|
|  count | 6705                                              | 6705              | 6705           | 6705 |
| unique | 6705                                              | 6705              | 2273           | 11   |
|   top  | ../data/raw/IRMAS_Training_Data//tru/[tru][cla... | [tru][cla]1954__1 | [tru][cla]1954 | voi  |
|  freq  | 1                                                 | 1                 | 3              | 778  |

Analizom pomoću Python biblioteke librosa moguće je iz audio zapisa dobiti glazbene značajke poput visine tona (pitch), tempa (bpm) te početka glazbe (onset). Metoda ekstrakcije visine tone nije savršena, no ipak je na box plotovima vidljiv logičan uzorak. Najmanju visinu tona imaju orgulje, dok najvišu ima klarinet. Također vidimo da flauta ima široku distribuciju vrijednosti. Tempo je prosječno jednak kod svakog instrumenata s uočljivim outlierima.

![bpm](https://user-images.githubusercontent.com/96391450/236402056-84a92c9d-adc8-4945-af89-ad8e9027af9b.png)

Slika 3. *Usporedba tempa za svaki instrument*


![pitch](https://user-images.githubusercontent.com/96391450/236402061-2b6649c0-7837-4773-b818-2f2069d14bb5.png)

Slika 4. *Usporedba visine tona za svaki instument*

### 2.2 Validacijski podaci

Validacijski podaci imaju različitu strukturu od podataka za treniranje. Ovdje se labeli nalaze unutar txt datoteke te se svi zapisi nalaze unutar jedne mape. Ukupno je 2874 audio zapisa. Svaki od tih zapisa sadrži dva kanala, ima frekvenciju uzorkovanja od 44.1 kHz te je varijabilne duljine, od 5 s do 20 s. U isječcima je prisutan najmanje jedan instrument, a najviše 5, dok prosječno svaki zapis sadrži dva instrumenta. 

Tablica 3. *Deskriptivna statistika numeričkih varijabli validacijski podataka*
|       | sample_rate | duration | channels | label_count |
|------:|------------:|---------:|---------:|------------:|
| count | 2874.0      | 2874.00  | 2874.0   | 2874.00     |
|  mean | 44100.0     | 16.89    | 2.0      | 1.71        |
|  std  | 0.0         | 4.99     | 0.0      | 0.72        |
|  min  | 44100.0     | 5.02     | 2.0      | 1.00        |
|  max  | 44100.0     | 20.00    | 2.0      | 5.00        |

Kao što je slučaj i s podacima za treniranje, uzorci su isječci od nekog veće audio zapisa. Dobiveno je da podaci sadrže 208 unikatnih audio zapisa iz kojih su dobiveni isječci. Najviše je isječaka (47) dobiveno iz pjesme „Bert Jansch – Avocet“.

Tablica 4. Deskriptivna statistika kategorijski varijabli validacijskih podataka
|        |                                             path |      fname |                song_name | inst |
|-------:|-------------------------------------------------:|-----------:|-------------------------:|-----:|
|  count | 2874                                             | 2874       | 2874                     | 2874 |
| unique | 2874                                             | 2874       | 208                      | 108  |
|   top  | ../data/raw/IRMAS_Validation_Data/Track 01-7.wav | Track 01-7 | 01) Bert Jansch - Avocet | pia  |
|  freq  | 1                                                | 1          | 47                       | 327  |


Analizom distribucije trajanja zapisa, uočljivo je da je najviše zapisa duljine oko 20 sekundi. Najviše je zapisa sa dva prisutna instrumenta, malo manje zapisa sadrži jedan instrument, dok ih samo nekolicina sadrži po 4 ili 5 instrumenata.

![val_trajanje](https://user-images.githubusercontent.com/96391450/236402815-d74a2165-525b-453d-8e6c-1dd933715c6f.png)

Slika 5. *Distribucija trajanja audio zapisa*


![val_labelcount](https://user-images.githubusercontent.com/96391450/236402825-c8db82cb-52b1-45e1-8886-37829059d062.png)

Slika 6. *Distribucija broja instrumenata po audio zapisu*

Ako gledamo ukupan broj svakog instrumenata, vidimo značajnu razliku u njihovom broju. Ljudski glas, klavir te električna gitara se nalaze u više od polovine (60.6%) svih isječaka, dok najmanje isječaka sadrži klarinet (1.3%). 

![val_inst](https://user-images.githubusercontent.com/96391450/236402905-e1a4664d-c019-4932-9491-40c2b3638c1f.png)

Slika 7. *Udio instrumenta u skupu za validaciju*

Uspoređujući broj instrumenata u podacima za treniranje i validaciju, uočljiva je značajna razlika. Podaci za treniranje imaju sličan broj uzoraka za svaki instrument, za razliku od podataka za validaciju gdje dominiraju navedeni instrumenti. Najvjerojatniji razlog tome je da su podaci za validaciju isječci iz popularnih pjesama što bi odgovaralo instrumentima koji se najviše koriste u pop i rock glazbi.

![usporedba_inst](https://user-images.githubusercontent.com/96391450/236403060-03afcb84-62f9-498d-a067-b328f8f3a23b.png)
Slika 8. *Usporedba relativnog udjela audio zapisa u oba skupa*

### 2.3 Zaključak

Podaci se značajno razlikuju između skupa za treniranje i validaciju. Osim razlike u duljini isječka, postoji razlika u distribuciji labela te u broju instrumenata u svakom isječku. Također su isječci u podacima za validaciju dobiveni iz manjeg broja pjesama. 

Iz svega navedenog zaključujemo da je potrebno pripremiti podatke za treniranje kako bi oni sadržavali više instrumenata u jednom uzorku. Potrebno je i produljiti kratke isječke u podacima za treniranje kako bi približno odgovarali duljini zapisa u podacima za treniranje. Također bi bilo dobro napraviti poseban test split koji bi se koristio za evaluaciju modela prije samog deploymenta. Razlog tome je da je velika mogućnost da model overfitta i na validacijskim podacima radi malog broja unikatnih pjesama iz kojeg su isječci dobiveni. Test set bi omogućio objektivnu procjenu točnosti modela na još neviđenim podacima.

Na kraju analize podataka zaključujemo da s obzirom na to da je potrebno predvidjeti 11 različitih klasa u jednom uzorku, količina i kvaliteta podataka za treniranje nije dovoljna kako bi se izradio model „od temelja“ te trenirao samo na tim podacima. Radi toga u ovom zadatku ćemo koristiti metodu prijenosnog učenja (transfer learning), u kojoj se koristi postojeći model treniran na sličnim podacima. Takav se model zatim prilagođava (fine tuning) vlastitim podacima pomoću posebnih metoda učenja.

<div style="page-break-after: always;"></div>

## 3. Odabir modela i priprema podataka

### 3.1 Odabir modela
Adekvatni model za fine tuning na ovom skupu podataka pronađen je na platformi Hugging Face. Hugging Face sadrži mnoštvo unaprijed treniranih modela, posebice modela tipa transformer. Modeli su dostupni preko njihove Python biblioteke transformers. Osim modela, dostupne su i funkcije koje pripremaju podatke za unos u modele. Za naše potrebe koristit ćemo Vision Transformer model pod nazivom [Audio Spectrogram Transformer](https://doi.org/10.48550/arXiv.2104.01778) (AST). AST postiže treći najbolji rezultat na stranici Papers With Code kod zadataka označivanja audio zapisa na AudioSet skupu podataka.

![baseline_model_selection](https://user-images.githubusercontent.com/96391450/236442872-10bebc5c-9194-45d1-aeca-47c16bcf46fd.png)

Slika 9. *Prikaz SOTA modela za audio tagging na stranici [Papers With code](https://paperswithcode.com/sota/audio-tagging-on-audioset)*

#### 3.1.1 Vision Transformeri
AST je po tipu modela [Vision Transformer](https://doi.org/10.48550/arXiv.2010.11929) (ViT). Ova skupina modela postala je SOTA (state of the art) za zadatke u području računalnog vida, a arhitektura modela je slična onoj u transformerima korištenih za NLP (natural language processing). ViT možemo podijeliti u tri osnovna dijela: embedding layer, transformer encoder te MLP glavu. Prije ulaska u embedding layer svaka slika se podijeli u manje dijelove (patcheve) te se svaki patch pretvori u visoko-dimenzionalnu vektorsku reprezentaciju (token) koja se zatim kombinira sa ostalim vektorima u embedding matricu. Matrica je dimenzija *sequence length x embedding size*. Matrici se zatim na početak pridodaje klasifikacijski token (cls token), odnosno dodatni skup parametera koji model može naučiti. Neki modeli poput DeiT-a dodaju još jedan token, tzv. distillation token za potrebe tehnike knowledge distillation (vidi kasnije). Prije prolaska kroz transformer encoder, embedding matrica se zbraja sa positional embedding matricom, koja nosi podatke o poziciji svakog patcha te ju model mora naučiti. Nakon zbrajanja podaci prolaze kod transformer encoder koji je analogan onome korištenom u NLP zadacima. Izlazni podaci, ili samo dio podataka iz cls tokena, zatim prolaze kroz MLP (multi-layer perceptron) glavu koja se sastoji od više fully connected layera koji nastoje smanjiti dimenzije podataka. Ovaj dio modela je varijabilan te se prilagođava svakom zadatku zasebno.

![Screenshot 2023-05-07 131017](https://user-images.githubusercontent.com/96391450/236674004-220a22e3-2c45-462e-8a7b-c140c84e90f2.png)

Slika 10. *Prikaz ViT modela ([izvor](https://doi.org/10.48550/arXiv.2010.11929))*

#### 3.1.2 Audio spectrogram transformer
AST je baziran na ViT arhitekturi te se razlikuje u samo nekoliko značajki. Za razliku od ViT-a gdje su ulazni podaci slike u boji (dimenzije: *visina x širina x kanal*) koje sadrže tri kanala za crvenu, zelenu i plavu boju, kod AST-a ulazni podaci su 2D matrice, odnosno spektrogrami. Također, pri dijeljenju slike u patcheve, AST koristi preklapanje između patcheva dok kod ViT-a nema preklapanja. Još jedna razlika je da je positional embedding interpoliran u veće dimenzije prilagođene za različite ulazne podatke kod AST-a. Glavu AST-a čini linearni sloj te layer normalizacija kroz koju prolaze outputi cls tokena. Model je treniran na AudioSet skupu podataka koji sadrži 2 084 320 audio zapisa dobivenih iz YouTube videa.

![image](https://user-images.githubusercontent.com/96391450/236442912-df45f2e2-c2c0-4a77-8a36-a95602e16499.png)

Slika 11. *Prikaz arhitekture AST-a ([izvor](https://doi.org/10.48550/arXiv.2104.01778))*

### 3.2 Priprema podataka
#### 3.2.1 Preprocesiranje podataka (klasa `PreprocessPipeline`)
U ovom koraku podatke ćemo učitati iz WAV datoteke. Zatim smanjujemo frekvenciju uzorkovanja na 16 kHz za potrebe AST modela. Također smanjujemo broj kanala sa stereo na mono te pretvaramo podatke u numpy array koji je input u FeatureExtractor klasu.

![image](https://user-images.githubusercontent.com/96391450/236667675-3c38873a-4695-40dd-8bbb-4d94dc91b913.png)

Slika 12. *Prikaz dimenzija i vrste objekta zvuka prije i poslije procesiranja*

#### 3.2.2. Izdvajanje značajki (klasa `FeatureExtractor`) 
Za što bolje rezultate prilikom fine tuneanja modela, koristit ćemo ASTFeatureExtractor klasu dostupnu u Hugging Face transformers biblioteci kako bi prilagodili podatke na jednak način kao i autori modela. ASTFeatureExtractor pretvara 1D zvukovni signal u 2D reprezentaciju koja sadrži podatke u vremenskoj i frekvencijskoj domeni - spektrogram. Spektrogram dobijemo tako da audio zapis podijelimo u više dijelova koji se preklapaju te u svakom tom dijelu izračunamo koje frekvencije dominiraju, odnosno njihov intenzitet, pomoću Fourierove transformacije. Dobivene frekvencije se zatim grupiraju u mel binove, a intenzitet se pretvori u logaritamsku skalu. Kao ulazni podatak modelu, koristi se spektrogram od 128 mel binova koji se normalizira sa srednjom vrijednošću i standardnom devijacijom AudioSet skupa podataka. Kako bi bilo moguće grupiranje ulaznih podataka (batching), svi podaci moraju biti jednake duljine u svakoj dimenziji. Radi toga je određena maksimalna duljina od 1024 u vremenskoj domeni te se spektrogramima nadodaju nule na kraj ili se skraćuju kako bi se postigla željena duljina. Za pretvorbu u spektrogram, FeatureExtractor klasa koristi stariju funkciju [`torchaudio.compliance.kaldi.fbank`](https://pytorch.org/audio/stable/generated/torchaudio.compliance.kaldi.fbank.html#torchaudio.compliance.kaldi.fbank). Umjesto hop length i window size, u ovoj se funkciji koriste pojmovi frame length i frame shift koji su izraženi u milisekundama. Frame length označava duljinu prozora odnosno segmenta audio zapisa na koji primjenjujemo Fourierovu transformaciju, a frame shift nam govori za koliko taj prozor pomaknemo (analogno kernel sizeu i strideu kod CNN-a). Naši audio zapisi prije augmentacija su duljine 3 sekunde. Stoga kada primjenimo FeatureExtractor na njih bez nadodavanja nuli (padding), dobit ćemo spektrogram dimenzija *128x298*. Formula za to je: *(duljina audio zapisa u ms - frame length) / frame shift + 1*. U funkciji je postavljena maksimalna duljina spektrograma od 1024 pa koristiće istu formulu dobijemo da to odgovara duljini audio zapisa od oko 10.3 sekundi. Svaki audio zapis koji je dulji od tog iznosa će biti izrezan.

![spec](https://user-images.githubusercontent.com/96391450/236667983-c4fd1c0e-eb7f-4f7c-953d-c9a3748bc1fc.png)

Slika 13. *Prikaz spektrograma nakon ekstrakcije značajki zvuka*


### 3.3 Augmentacija  (modul `preprocess.py` i `transforms.py`)
Augmentacija je proces umjetnog povećanja broja uzoraka na način da modificiramo kopije postojećih podataka. Time sprječavamo da model nauči  detalje svakog uzorka umjesto generalne karakteristike klase koje pripada. Najčešće metode augmentacije kod slika su rotacije, promjene strane, sheer, promjene boje, izrezivanje dijelova i slično. S obzirom na to da su pozicijski podaci bitni kod spektrograma, rotacije koje mijenjaju njihov odnos narušile bi kvalitetu uzoraka. Stoga su u ovom projektu korištene samo augmentacije na spektrogramu koje maskiraju određene dijelove, dok su podaci najviše augmentirani prije pretvorbe u spektrogram.

#### 3.3.1 Augmentacija zvuka
Prema uzoru na rad *[Augmentation Methods on Monophonic Audio for Instrument Classification in Polyphonic Music](https://arxiv.org/abs/1911.12505)*, zvuk  je augmentiran tako da su dva audio zapisa kombinirana u jedan, s time da su audio zapisi prije samog kombiniranja usklađeni po visini tona ili tempu. Tempo i visina tona dobiveni su pomoću funkcija iz librosa biblioteke. Skup podataka sadrži 11 instrumenata pa je time dobiveno 55 kombinacija istih. Ekstrakcija tempa i visine tona traje dugo, stoga su navedene karakteristike određene prije samog kombiniranja koristeći multiprocessing te su na kraju spremljene u csv formatu. Prilikom kombiniranja također je korišten multiprocessing te su dobivene datoteku spremljene u WAV formatu s frekvencijom uzorkovanja 16 kHz kako bi veličina datoteke bila što manja. Ovim postupkom izrađena su tri nova skupa podataka: kombinacije dva instrumenta s usklađivanjem po visini, zatim po tempu te jedan bez usklađivanja.

Zapisi su usklađeni po tempu na način da je ekstrahiran beats per minute (bpm) pomoću funkcije [*librosa.beat.beat_track*](https://librosa.org/doc/main/generated/librosa.beat.beat_track.html#librosa-beat-beat-track) te je zatim primijenjena time shift funkcija. Kako bi beatovi započeli u isto vrijeme, usklađeni su i počeci svakog beata (onset).

![enter image description here](https://librosa.org/doc/main/_images/librosa-beat-beat_track-1.png)

Slika 14. [*Prikaz detekcije tempa*](https://librosa.org/doc/main/generated/librosa.beat.beat_track.html)

Dva instrumenta koja sviraju isti ton imaju različite spektrograme. Naime, iako je osnovna frekvencija koju sviraju jednaka, instrumenti se razliku po boji tona, odnosno u višim harmonicima. 

![two_specs](https://user-images.githubusercontent.com/96391450/236670290-6d057ce0-039d-4958-bcd6-46349d0b14e7.png)

Slika 15. *Dva spektrograma koji prikazuju C5 ton (523 Hz) na različitim instrumentima*

Radi toga je isprobano uskladiti instrumente po visini tona, kako bi im osnovna frekvencija bila jednaka, a model bi ih pokušao razlikovati samo po višim harmonicima. Za ekstrakciju visine tona korištena je pYIN metoda implementirana u librosa biblioteci u funkciji [*librosa.pyin*](https://librosa.org/doc/main/generated/librosa.pyin.html).

![enter image description here](https://librosa.org/doc/main/_images/librosa-pyin-1.png)

Slika 16. *Prikaz dobivenih visina tona pomoću pYIN metode*

Time su dobivene vrijednosti visine tona za svaki frame audio zapisa. Za dobivanje prosječne visine tona kroz čitav audio zapis, izračunata je geometrijska srednja vrijednost. Pomoću pitch shift funkcije je zatim promijenjena visina tona oba audio zapisu na jednaku vrijednost. 

Dodatna augmentacija koja je provedena na zvuku tijekom samog treniranja je produljivanje segmenta zvuka  tako da se isječak više puta ponavlja. Broj ponavljanja je nasumičan za svaki uzorak, a određeno je da on maksimalno može iznositi 6.

#### 3.3.2 Augmentacija spektrograma  
Za spektrograme su korištene dvije augmentacije prisutne u torchaudio biblioteci. Funkcije nasumično „brišu“ (maskiraju) određene dijelove spektrograma u frekvencijskoj ili vremenskoj domeni.

![masked_spec](https://user-images.githubusercontent.com/96391450/236672637-5db2d0f9-4d8b-4787-80ae-918064b0d66b.png)

Slika 17. *Prikaz augmentacija spektrograma*

### 3.4 Priprema labela
Labeli su ekstrahirani iz naziva mape ili txt datoteke, ovisno o tome radi li se o skupu podataka za treniranje ili validaciju. Dobiveni labeli su lista string objekata te ih takve neuronske mreže ne mogu koristiti. Radi toga je učinjen one-hot encoding, proces gdje se kategorijski podaci prikažu jednodimenzionalnim vektorom koji sadrži nule i jedinice. Ako je label prisutan, označen je s 1, ako nije onda s 0. Time je dobiven vektor dimenzije 11x1.

<div style="page-break-after: always;"></div>

## 4. Modeliranje

### 4.1 Priprema modela
Trenirani weightovi za model preuzeti su sa Hugging Face platforme. Kako bi model  mogli fine tuneati na datasetu, na tijelo modela dodana je glava koja producira vektor s jednakim brojem dimenzija koliko je klasa. Glava se sastoji od layer normalization sloja, dropout sloja (kako bi se smanjio overfitting) te linearnog sloja. Output modela su realni brojevi koje je potrebno provesti kroz sigmoidnu funkciju kako bi dobili vjerojatnosti.

### 4.2 Priprema skripte za treniranje
S obzirom na to da se radi o velikom modelu sa skoro 100 milijuna parametara, potrebno je prilagoditi skriptu za treniranje kako bi se model mogao trenirati na slabijem hardveru. Za treniranje se obavezno koristio jedan GPU ili više, ako su bili dostupni. Korišten je najveći mogući batch size koji stane u memoriju grafičke kartice. Taj batch size je bio vrlo mali, stoga je korištena tehnika nakupljanja gradijenta (gradient accumulation). Tom tehnikom gradijenti se akumuliraju tijekom n broj batcheva/koraka te se zatim ažuriraju parametri. To omogućuje treniranje s većim efektivnim batchevima koji iznose *n x batch size*. Druga tehnika za brže treniranje i manje korištenje memorije je mixed precision. Tom tehnikom korištene su dvije numeričke preciznosti: puna preciznost (FP32) te djelomična preciznost (FP16) koja troši manje memorije te je brža na modernim grafičkim karticama.

### 4.2 Odabir evaluacijske metrike
Kao evaluacijska metrika korišten je mean average precision (mAP). Prednost ove metrike je što nisu potrebni pragovi (thresholds) za dobivanje rezultata, adekvatna je za nebalansirane labele te podržava multi-label klasifikaciju. 

### 4.3 Baseline model
Na prvoj iteraciji korišten je AST model s MLP glavom koja se sastojala od layer normalizacije te linearnog sloja. Omogućeno je bilo treniranje samo novo-dodane glave, dok je ostatak modela bio „smrznut“, odnosno parametri mu se nisu mijenjali tijekom treniranja. Time je dobiven sljedeći rezultat: `0.6 mAP` , koji je korišten kao baseline za usporedbu kod daljnjih izmjena modela. Prilikom treniranja baseline modela korišten je ADAM optimizer, nije korišten weight decay ni learning rate scheduler, a broj epoha je iznosio 5. Model je bio treniran podacima gdje su dva audio isječka kombinirana, no nisu bila usklađena po tempu ni visini tona. 

### 4.4 Transfer learning
Pri daljnjim iteracijama i nadogradnjama modela korišteno je nekoliko tehnika koje se često primjenjuju kod transfer learninga na Kaggle natjecanjima. Prvi korak je bio omogućiti da se čitavi model trenira, a ne samo glava. To je značajno produljilo trajanje jedne epohe te povećalo zauzetost radne memorije. Stoga je smanjen batch size na 8 te je postavljeno da se gradijenti akumuliraju tijekom 4 batcha.

#### 4.4.1 Learning rate scheduler
Prilikom treniranja poželjno je imati promjenjivu stopu učenja kako bi model pronašao što bolji minimum funkcije. Tijekom treniranja ovog modela korišten je one cycler lr scheduler. Ovaj scheduler tijekom jednog ciklusa treniranja podiže stopu učenje do neke maksimalne vrijednosti te je zatim snižava to neke minimalne vrijednosti. Faza snižavanja slijedi kosinusnu funkciju ili linearnu, no češće se ipak koristi prva. Također se može podesiti koliko se koraka stopa učenja diže do maksimalne. Autori navode kako ovaj scheduler ima i regularizacijsku ulogu jer se mogu koristiti veće stope učenja, no to ovisi o korištenom modelu.

#### 4.4.2 Optimizer
Često korišten optimizer kod fine tuneanja velikih transformer modela je AdamW. Ovaj optimizer je modifikacija ADAM algoritma sa različitom implementacijom weight decaya.

#### 4.4.3 Layer-wise Learning Rate Decay (LLRD)
Kod transfer learninga model je prije treniran na nekom sličnom skupu podataka. Kako ne bi narušili te istrenirane parametre u potpunosti, poželjno je ili ih smrznuti ili koristiti nisku stopu učenja. Jedna od često korištenih metoda je diferencijalna stopa učenja. Ovom metodom koriste se različite vrijednosti stope učenja za tijelo modela i glavu. S obzirom na to da glava sadrži novo-inicijalizirane parametre korisno ju je trenirati s većom stopom učenja od tijela. Jedan korak dalje od diferencijalne stope učenja je LLRD. Ovdje ne postoje samo dvije stope učenja već je za svaki sloj postavljena druga stopa. Najvećom stopu treniramo glavu, dok svaki sljedeći sloj dublje u modelu ima za neki postotak manju stopu učenja. Najdublji slojevi imaju najmanju stopu jer najčešće njihovi parametri sadrže neke generalne karakteristike podataka, dok ovi viši slojevi sadrže karakteristike specifične za skup podataka na kojem je model treniran. 

![W B Chart 07_05_2023, 12 52 39 pm](https://user-images.githubusercontent.com/96391450/236673200-d0d2e3d4-e1a8-4ffb-b42d-9de88f5613e6.png)Slika 18. *Prikaz stope učenja za svaki sloj te learning rate schedulinga*

#### 4.4.4 Dropout
Prilikom treniranja primijećen je overfitting modela. Najvjerojatniji je razlog da je model prekompleksan za ovaj manji skup podataka. Radi toga dodan je dropout sloj između normalizacijskog i linearnog sloja na glavi modela.

#### 4.4.5 Loss function
Kao loss funkcija korišten je binary crossentropy loss. Ova vrsta lossa je pogodna za multi-label klasifikaciju te sadrži i sigmoidni sloj s obzirom da nam model ne izbacuje vrijednosti između 0 i 1. Nisu korišteni nikakvi weightovi koji bi balansirali klase.
### 4.5 Knowledge distillation

Knowledge distillation je tehnika prijenosa znanja na model sa manjim brojem parametara. Manji modeli  su pogodniji za deployment jer zauzimaju manje memorije te su brži. Postoje više tehnika knowledge distillationa. U ovom zadatku korištena je tehnika specifična za varijantu ViT modela koja se naziva [Data-Efficient Image Transformer](https://doi.org/10.48550/arXiv.2012.12877) (DeiT). Ova vrsta ViT-a sadrži dodatni distillation token koji je u interakciji sa cls tokenom i patch tokenima. Prilikom treniranja računa se loss između outputa cls tokena manjeg modela (student) te pravih labela i outputa distill tokena te predikcija većeg (teacher) modela. Ukupni je loss zatim aritmetička sredina tih dvaju vrijednosti. Prilikom predikcije, prave outpute student modela dobijemo tako da uprosječimo outpute cls i distill tokena koji su prije prošli kroz linearni sloj.
Odlučeno je da će se model koji je odabran za deployment koristiti kao teacher modela, dok će kao student model koristiti AST model koji je konfiguriran slično kao DeiT-Ti model. Student model je treniran na tri skupa podataka istovremeno: skupu podataka dobivenom kombiniranje dva audio zapisa bez usklađivanja po visini tona i tempu, s usklađivanjem po tempu te na skupu s usklađivanje po visini. Kao početni parametri student modela korišteni su interpolirani parametri teacher modela što se pokazalo boljom opcijom nego da su parametri nasumično inicijalizirani.

![](https://3033184753-files.gitbook.io/~/files/v0/b/gitbook-legacy-files/o/assets%2F-MM9anUwG1_XXIkWZ5fh%2F-MVUUmPm4vO5KaEUk6nu%2F-MVV2JdglWLYISDeWSCE%2Fdeit-experiment1.png?alt=media&token=3448b60d-5846-4347-a6f5-6778e396ccc3)Slika 19. *Konfiguracije različitih DeiT modela ([izvor](https://housekdk.gitbook.io/ml/ml/computer-vision-transformer-based/deit-training-data-efficient-image-transformers-and-distillation-through-attention))*
### 4.6 Pokušaji
Prva loss funkcija koja je isprobana bila je Focal Loss. Naime, Focal Loss se pokazao kao dobra funkcija kod jednog Kaggle natjecanja gdje je isto multi-label klasifikacijski problem. No, na ovom skupu podataka ipak je bolji BCE loss iako su razlike minimalne.

Isprobano je također bilo balansiranja klasa u loss funkciji, no odlučeno je ipak da je bolja opcija na kraju prilagoditi pragove jer je lakše pronaći najbolje pragove nego weightove za svaku klasu.

Umjesto feature extractora za model isprobani su spektrogrami drugih konfiguracija s različitim brojem mel binova i frekvencijom uzorkovanja.

Na početku su isprobani razni modeli za računalni vid poput Resnet i VGG, koji nisu bili prije trenirani ili su bili trenirani na ImageNet skupu podataka. Također je isproban RNN tipa LSTM. Niti jedan model nije se pokazao uspješan kao AST.


<div style="page-break-after: always;"></div>

## 5. Evaluacija
Rezultati modela su bili evaluirani nakon svake iteracije i promjene. Glavna metrika koja je korištena je mean average precision jer ne zahtjeva pragove. Za konačnu evaluaciju na testnom skupu odabrano je 6 modela koji su koristili različitu loss funkciju ili su bili trenirani na različitom skupu podataka. Kao dodatne evaluacijske metrike korištene su hamming score te mean f1 score. Hamming score je metrika koja prikazuje ukupnu točnost modela te je glavna metrika evaluacije u ovom nagradnom zadatku. Jedan od načina izračunavanja ove metrike je da odredimo točnost za svaki instrument te izračunamo aritmetičku sredinu tih vrijednosti. Ova metrika nije pogodna za nebalansirane labele s obzirom na to da modeli koji predviđaju samo nule mogu postići visoku vrijednost točnosti pa time i hamming scorea. U ovom skupu podataka svaki zapis ima po najviše 5 instrumenata od mogućih 11  pa zaključujemo da se radi o nebalansiranim podacima. Radi toga je potrebno  prvo izračunati baseline točnost s modelom koji predviđa samo nule. Ovakav model bi postigao sljedeće rezultate: 


|      | Val Acc | Val mAP | Val F1 | Test Acc | Test mAP | Test F1 |
|-----------:|--------:|--------:|-------:|---------:|---------:|--------:|
| All zeroes | 0.8459  | 0.1541  | 0.0    | 0.842927 | 0.157073 | 0.0     |

F1 score je pogodnija metrika za nebalansirane podatke jer uzima u obzir osjetljivost (recall) i pozitivnu prediktivnu vrijednost (precision) modela. Radi toga će modeli koji predviđaju samo nule imati nisku osjetljivost dok će modeli koji predviđaju samo jedinice imati nisku pozitivnu prediktivnu vrijednost. Nekih instrumenata ima samo u nekoliko primjera, stoga želimo da ih model prepozna, no ako optimiziramo pragove 
prema točnosti, mogao bi model postati preosjetljiv za te rijetke instrumente ili premalo osjetljiv. Najbolje pragove smo radi toga odabrali na validacijskom setu na način da smo optimizirali F1 score za svaki instrument.

U sljedećoj tablici vidimo rezultate koji su postigli trenirani modeli:
|               Weight |  Val Acc |  Val mAP |   Val F1 | Test Acc | Test mAP |  Test F1 |
|---------------------:|---------:|---------:|---------:|---------:|---------:|---------:|
| bpm_sync_bce         | 0.927529 | 0.865198 | 0.765982 | 0.909157 | 0.826800 | 0.705824 |
| pitch_sync_bce       | 0.925636 | 0.861343 | 0.760680 | 0.907122 | 0.820174 | 0.701609 |
| no_sync2_bce         | 0.927468 | 0.871443 | 0.758045 | 0.909025 | 0.834264 | 0.690806 |
|                      |          |          |          |          |          |          |
| averaged_weights_bce | 0.927957 | 0.870258 | 0.766727 | 0.909616 | 0.830385 | 0.704143 |

Zadnji red u tablici prikazuje rezultate modela koji je dobiveni na način da se uprosječe parametri ostalih modela. Takav pristup je mogući jer su svi modeli trenirani s istim hiperparametrima. Jedino su se razlikovali u tome na kojem su procesiranom skupu podataka trenirani.
Uočavamo da je najbolja točnost (hamming score) dobivena kod korištenja uprosječenog modela, iako je mean average precision bolji na no_sync modelu, najvjerojatnije jer je tijekom sweep korišten upravo taj model. Odlučili smo se da ćemo u produkciju staviti uprosječen model zbog najboljeg rezultata točnosti na oba seta te zbog mogućnosti da ima bolju generalizaciju od ostalih modela.
Izračunajući F1 score na testnom setu za svaki instrument  dobivamo sljedeće vrijednosti:

![index](https://user-images.githubusercontent.com/96391450/236689108-ee064273-46e6-4ce5-b468-668f2b08060a.png)

Uočavamo da model loše klasificira instrumente poput violončela i klarineta, no pjevački glas skoro savršeno predviđa. Ovo svojstvo modela može poslužiti korisnicima kako bi klasificirali glazbenu kolekciju na instrumentalnu te onu sa pjevanjem.

Bolju je točnost modela zasigurno moguće postići tako da provedemo više hyperparameter sweepova, koristimo drugačiji pristup kod podjele validacijskog seta i test seta i koristimo dodatni skup podataka.

Manji model koji smo dobili knowledge distillation tehnikom postiže sljedeće rezultate:
|          Weight |  Val Acc |  Val mAP |  Val F1 | Test Acc | Test mAP | Test F1 |
|----------------:|---------:|---------:|--------:|---------:|---------:|--------:|
| speed_model_ast | 0.900665 | 0.756275 | 0.54436 | 0.888087 | 0.698596 | 0.4658  |

Vidljivo je da su rezultati dosta lošiji od većeg modela, no razlog tome može biti da nismo odabrali najbolje hiperparametre za treniranje i distilaciju. Potrebno je provesti sweep kako bi se pronašle najbolje vrijednosti te isprobati druge vrste distilacije i konfiguracije modela.

## 6. Primjena rezultata
U produkciju su stavljena dva modela: veći model koji smo dobili tako da smo uprosječili parametre triju modela te manji model koji je dobiven knowledge distillation tehnikom. Izrađen je API koji komunicira s frontendom te je sav potreban kod za produkciju zapakiran u Docker kontejner. Kontejneri su virtualna okruženja koja sadrže sve što je potrebno za pokretanje aplikacije. Prije izrade kontejnera API je testiran unit testovima. Napravljen je i logging svih API requesta, a u budućnosti se planira napravi čitavi CI/CD pipeline.

<div style="page-break-after: always;"></div>

## 7. Zaključak i zahvala
 Zahvaljujemo se organizatorima i partnerskim poduzećima na odličnim radionicama te na kreativnom i originalnom zadatku. 
<div style="page-break-after: always;"></div>
