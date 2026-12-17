"""Build normalized Param 2 Embedding indices for records and authority anchors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.embedder import Param2Embedder, l2_normalize

DATA_DIR = Path(__file__).resolve().parent / "data"
RECORDS_PATH = DATA_DIR / "records.json"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
ANCHORS_PATH = DATA_DIR / "anchors.npy"
ANCHORS_META_PATH = DATA_DIR / "anchors_meta.json"

AUTHORITY_ANCHORS: List[Dict[str, Any]] = [
    {
        "name": "Consumer Court",
        "forum": "Consumer Commission (DCDRC / NCDRC) & National Consumer Helpline 1915",
        "portal": "https://consumerhelpline.gov.in",
        "description": (
            "Consumer Court, District Consumer Disputes Redressal Commission (DCDRC), "
            "Consumer Protection Act 2019, defective goods, faulty mobile phone or appliance, "
            "deficient service, e-commerce order refund refusal, warranty denial, hidden bank "
            "or airline flight cancellation refund, DGCA compensation, insurance claim rejection, "
            "TRAI telecom spam or broadband refund, hospital overbilling, coaching fee refund, "
            "electricity bill dispute, MRP overcharging, and failed UPI or ATM reversal."
        ),
        "key_rights": {
            "en": [
                "You have the right to a full refund, replacement, or repair if a product is defective or a service is cancelled/poor.",
                "Companies cannot refuse refunds using hidden 'no return' clauses for faulty goods or cancelled services.",
                "You can file a complaint online from home via the National Consumer Helpline (1915) without hiring a lawyer.",
                "You can claim compensation for mental harassment and extra expenses caused by unfair trade practices.",
            ],
            "hi": [
                "यदि कोई उत्पाद खराब है या सेवा रद्द/अधूरी है, तो आपको पूरा रिफंड, बदलाव या मुफ्त मरम्मत पाने का अधिकार है।",
                "कंपनियाँ खराब सामान या रद्द की गई सेवा पर छिपे हुए 'नो रिटर्न' नियमों का बहाना बनाकर रिफंड नहीं रोक सकतीं।",
                "आप बिना वकील रखे घर बैठे राष्ट्रीय उपभोक्ता हेल्पलाइन (1915) या ई-दाखिल पोर्टल पर ऑनलाइन शिकायत दर्ज कर सकते हैं।",
                "अनुचित व्यापार व्यवहार से हुई मानसिक परेशानी और अतिरिक्त खर्च के लिए आप मुआवजे का दावा कर सकते हैं।",
            ],
            "mr": [
                "वस्तू सदोष असल्यास किंवा सेवा रद्द/निकृष्ट असल्यास तुम्हाला पूर्ण परतावा, बदली किंवा दुरुस्ती मिळण्याचा हक्क आहे.",
                "सदोष वस्तू किंवा रद्द केलेल्या सेवेसाठी कंपन्या लपविलेल्या 'नो रिटर्न' अटींवरून परतावा नाकारू शकत नाहीत.",
                "वकील न ठेवता तुम्ही घरबसल्या राष्ट्रीय ग्राहक हेल्पलाइन (1915) वर ऑनलाइन तक्रार नोंदवू शकता.",
                "अनुचित व्यापार पद्धतीमुळे झालेल्या मानसिक त्रासासाठी आणि अतिरिक्त खर्चासाठी तुम्ही नुकसानभरपाई मागू शकता.",
            ],
            "ta": [
                "பொருள் பழுதாக இருந்தாலோ சேவை ரத்து செய்யப்பட்டாலோ முழு பணத்தைத் திரும்பப் பெறவோ, மாற்றவோ, பழுதுபார்க்கவோ உங்களுக்கு உரிமை உண்டு.",
                "குறைபாடுள்ள பொருட்களுக்கு மறைமுக 'ரிட்டர்ன் இல்லை' விதிகளைக் காட்டி நிறுவனங்கள் பணத்தைத் தர மறுக்க முடியாது.",
                "வழக்கறிஞர் இல்லாமல் வீட்டிலிருந்தே தேசிய நுகர்வோர் உதவி எண் (1915) மூலம் ஆன்லைனில் புகார் அளிக்கலாம்.",
                "நியாயமற்ற வர்த்தக நடைமுறையால் ஏற்பட்ட மன உளைச்சல் மற்றும் கூடுதல் செலவுகளுக்கு இழப்பீடு கோரலாம்.",
            ],
            "bn": [
                "পণ্য ত্রুটিপূর্ণ হলে বা পরিষেবা বাতিল/খারাপ হলে আপনার সম্পূর্ণ টাকা ফেরত, বদল বা মেরামতির অধিকার রয়েছে।",
                "ত্রুটিপূর্ণ পণ্য বা বাতিল হওয়া পরিষেবার ক্ষেত্রে কোম্পানিগুলি গোপন 'নো রিটার্ন' শর্ত দেখিয়ে টাকা ফেরত আটকাতে পারে না।",
                "উকিল ছাড়াই আপনি ঘরে বসে জাতীয় ক্রেতা হেল্পলাইন (1915)-এর মাধ্যমে অনলাইনে অভিযোগ জানাতে পারেন।",
                "অন্যায় ব্যবসায়িক আচরণের কারণে হওয়া মানসিক হয়রানি ও অতিরিক্ত খরচের জন্য আপনি ক্ষতিপূরণ দাবি করতে পারেন।",
            ],
        },
    },
    {
        "name": "RERA Housing",
        "forum": "State RERA Authority & Real Estate Appellate Tribunal (REAT)",
        "portal": "https://rera.mohua.gov.in/",
        "description": (
            "RERA Housing, Real Estate Regulation and Development Act 2016, builder delay in "
            "flat or apartment possession, homebuyer refund with interest, monthly delay "
            "compensation, structural defects or seepage within 5 years of possession, "
            "10 percent advance booking cap before registered Agreement for Sale, hidden carpet "
            "area reduction, occupancy certificate, parking rights, builder fund diversion, "
            "and landlord illegally withholding tenant rent security deposit."
        ),
        "key_rights": {
            "en": [
                "You have the right to get possession of your flat on the exact date promised in your builder-buyer agreement.",
                "If the builder delays handover, you can either withdraw and get a 100% refund with interest or claim monthly interest for every month of delay.",
                "Builders cannot charge for 'super built-up area'—you only pay for actual RERA carpet area.",
                "Any structural defect within 5 years of possession must be repaired by the builder free of cost within 30 days.",
            ],
            "hi": [
                "आपको बिल्डर-बायर समझौते में तय तारीख पर अपने फ्लैट का पजेशन पाने का पूरा कानूनी अधिकार है।",
                "यदि बिल्डर देरी करता है, तो आप ब्याज सहित 100% रिफंड ले सकते हैं या हर महीने की देरी पर मासिक ब्याज मांग सकते हैं।",
                "बिल्डर 'सुपर बिल्ट-अप एरिया' के पैसे नहीं वसूल सकता—आपको केवल वास्तविक RERA कारपेट एरिया के लिए भुगतान करना है।",
                "पजेशन के 5 साल के भीतर किसी भी निर्माण या सीलन संबंधी खराबी को बिल्डर को 30 दिनों के अंदर मुफ्त ठीक करना होगा।",
            ],
            "mr": [
                "बिल्डर-बायर करारनाम्यात दिलेल्या अचूक तारखेला तुम्हाला तुमच्या फ्लॅटचा ताबा मिळण्याचा हक्क आहे.",
                "बिल्डरने ताबा देण्यास उशीर केल्यास, तुम्ही व्याजासह 100% परतावा घेऊ शकता किंवा प्रत्येक महिन्याच्या उशिरासाठी मासिक व्याज मागू शकता.",
                "बिल्डर 'सुपर बिल्ट-अप एरिया'साठी शुल्क आकारू शकत नाही—तुम्ही फक्त प्रत्यक्ष RERA कार्पेट एरियाचेच पैसे देता.",
                "ताबा मिळाल्यापासून 5 वर्षांच्या आत कोणताही बांधकाम दोष आढळल्यास बिल्डरला 30 दिवसांत तो मोफत दुरुस्त करावा लागतो.",
            ],
            "ta": [
                "ஒப்பந்தத்தில் வாக்களிக்கப்பட்ட சரியான தேதியில் உங்கள் வீட்டின் சாவியைப் (possession) பெற உங்களுக்கு உரிமை உண்டு.",
                "கட்டுமான நிறுவனம் தாமதித்தால், வட்டியுடன் 100% பணத்தைத் திரும்பப் பெறலாம் அல்லது தாமதமான ஒவ்வொரு மாதத்திற்கும் வட்டி கோரலாம்.",
                "'சூப்பர் பில்ட்-அப் ஏரியா'வுக்கு கட்டணம் வசூலிக்க முடியாது—உண்மையான RERA கார்ப்பெட் ஏரியாவுக்கு மட்டுமே பணம் செலுத்த வேண்டும்.",
                "வீடு ஒப்படைக்கப்பட்ட 5 ஆண்டுகளுக்குள் ஏற்படும் கட்டிடக் குறைபாடுகளை கட்டுமான நிறுவனம் 30 நாட்களுக்குள் இலவசமாகச் சரிசெய்ய வேண்டும்.",
            ],
            "bn": [
                "চুক্তিপত্রে উল্লিখিত নির্দিষ্ট তারিখেই আপনার ফ্ল্যাটের দখল (পজেশন) পাওয়ার সম্পূর্ণ অধিকার রয়েছে।",
                "বিল্ডার দেরি করলে আপনি সুদসহ ১০০% টাকা ফেরত নিতে পারেন অথবা প্রতি মাসের বিলম্বের জন্য মাসিক সুদ দাবি করতে পারেন।",
                "বিল্ডার 'সুপার বিল্ট-আপ এরিয়া'র জন্য টাকা চাইতে পারে না—আপনি কেবল প্রকৃত RERA কার্পেট এরিয়ার দাম দেবেন।",
                "দখল পাওয়ার ৫ বছরের মধ্যে কোনো নির্মাণগত ত্রুটি দেখা দিলে বিল্ডারকে ৩০ দিনের মধ্যে বিনামূল্যে তা মেরামত করতে হবে।",
            ],
        },
    },
    {
        "name": "Cyber Crime",
        "forum": "National Cyber Crime Reporting Portal & Helpline 1930",
        "portal": "https://cybercrime.gov.in",
        "description": (
            "Cyber Crime, Information Technology Act 2000 Sections 66C 66D 66E 67, online fraud, "
            "UPI phishing scam, OTP or KYC scam, digital arrest scam, fake loan or investment app, "
            "identity theft, email or social media account hacking, morphed photos, sextortion, "
            "non-consensual intimate image sharing, cyberstalking, and personal data breach."
        ),
        "key_rights": {
            "en": [
                "You have zero liability for unauthorized UPI/bank fraud if you report it immediately (within 3 working days to your bank and 1930).",
                "Dial 1930 immediately to freeze the fraudster's bank account before the stolen money is withdrawn.",
                "Sharing personal photos, blackmail, or online impersonation is a punishable crime—you can file an anonymous complaint online.",
                "Banks must reverse failed UPI/ATM debits automatically within T+1 to T+5 days or pay ₹100/day penalty.",
            ],
            "hi": [
                "अनधिकृत UPI या बैंक धोखाधड़ी की रिपोर्ट 3 कार्यदिवसों के भीतर बैंक और 1930 पर करने पर आपकी शून्य देनदारी (Zero Liability) होती है।",
                "ठगे गए पैसे निकाले जाने से पहले ठग का बैंक खाता फ्रीज कराने के लिए तुरंत 1930 डायल करें।",
                "निजी तस्वीरें साझा करना, ब्लैकमेल या ऑनलाइन फर्जी पहचान बनाना दंडनीय अपराध है—आप गुमनाम रूप से ऑनलाइन शिकायत कर सकते हैं।",
                "असफल UPI या ATM लेनदेन का पैसा बैंकों को T+1 से T+5 दिनों में स्वतः वापस करना होता है, वरना ₹100/दिन हर्जाना देना होगा।",
            ],
            "mr": [
                "अनधिकृत UPI किंवा बँक फसवणुकीची तक्रार 3 कामकाजाच्या दिवसांत बँक आणि 1930 वर केल्यास तुमची जबाबदारी शून्य असते.",
                "चोरीला गेलेले पैसे काढण्यापूर्वी फसवणूक करणाऱ्याचे बँक खाते गोठवण्यासाठी त्वरित 1930 वर कॉल करा.",
                "वैयक्तिक फोटो शेअर करणे, ब्लॅकमेल किंवा ऑनलाइन बनावट ओळख तयार करणे हा दंडनीय गुन्हा आहे—तुम्ही ऑनलाइन निनावी तक्रार करू शकता.",
                "अयशस्वी UPI/ATM व्यवहाराचे पैसे बँकांना T+1 ते T+5 दिवसांत आपोआप परत करावे लागतात, अन्यथा प्रतिदिन ₹100 दंड भरावा लागतो.",
            ],
            "ta": [
                "அங்கீகரிக்கப்படாத UPI/வங்கி மோசடியை 3 வேலை நாட்களுக்குள் வங்கிக்கும் 1930-க்கும் புகார் செய்தால் உங்களுக்கு எந்தப் பொறுப்பும் இல்லை.",
                "திருடப்பட்ட பணம் எடுக்கப்படும் முன் மோசடியாளரின் வங்கிக் கணக்கை முடக்க உடனே 1930-ஐ அழைக்கவும்.",
                "தனிப்பட்ட புகைப்படங்களைப் பகிர்தல், மிரட்டல் அல்லது ஆன்லைன் ஆள்மாறாட்டம் தண்டனைக்குரிய குற்றம்—ரகசியமாக ஆன்லைனில் புகார் அளிக்கலாம்.",
                "தோல்வியடைந்த UPI/ATM பணத்தை வங்கிகள் T+1 முதல் T+5 நாட்களுக்குள் தானாகத் திருப்பித் தர வேண்டும், இல்லையெனில் நாள் ஒன்றுக்கு ₹100 அபராதம் தர வேண்டும்.",
            ],
            "bn": [
                "অননুমোদিত UPI বা ব্যাংক প্রতারণার ঘটনা ৩ কর্মদিবসের মধ্যে ব্যাংক ও ১৯৩০-এ জানালে আপনার কোনো দায় থাকে না।",
                "টাকা তুলে নেওয়ার আগেই প্রতারকের ব্যাংক অ্যাকাউন্ট ফ্রিজ করতে অবিলম্বে ১৯৩০ নম্বরে ফোন করুন।",
                "ব্যক্তিগত ছবি ছড়ানো, ব্ল্যাকমেইল বা অনলাইনে ভুয়া পরিচয় ব্যবহার দণ্ডনীয় অপরাধ—আপনি পরিচয় গোপন রেখেও অনলাইনে অভিযোগ করতে পারেন।",
                "ব্যর্থ UPI বা ATM লেনদেনের টাকা ব্যাংককে T+1 থেকে T+5 দিনের মধ্যে স্বয়ংক্রিয়ভাবে ফেরত দিতে হবে, নাহলে প্রতিদিন ₹১০০ জরিমানা দিতে হবে।",
            ],
        },
    },
    {
        "name": "Labor & Employment",
        "forum": "Labour Commissioner / Industrial Tribunal / ICC (POSH)",
        "portal": "https://labour.gov.in",
        "description": (
            "Labor and Employment, unpaid salary or withheld full and final settlement, illegal "
            "wage deductions, Payment of Wages Act, Code on Wages, gratuity denied after 5 years "
            "of continuous service, arbitrary termination or retrenchment without notice pay under "
            "Industrial Disputes Act, provident fund EPFO dispute, and workplace sexual harassment "
            "complaint under POSH Act."
        ),
        "key_rights": {
            "en": [
                "Your employer cannot withhold your earned salary or full-and-final settlement arbitrarily.",
                "After 1 year of continuous service, you cannot be terminated without prior written notice (or notice pay).",
                "Employers must deposit your PF (EPF) and ESI deductions—withholding PF after deducting it from salary is an offense.",
                "You have the right to a safe, harassment-free workplace (POSH Act) and 26 weeks of paid maternity leave (for eligible women employees).",
            ],
            "hi": [
                "आपका नियोक्ता आपकी अर्जित सैलरी या फुल-एंड-फाइनल सेटलमेंट मनमाने ढंग से नहीं रोक सकता।",
                "1 वर्ष की निरंतर सेवा के बाद, आपको पूर्व लिखित नोटिस (या नोटिस वेतन) दिए बिना नौकरी से नहीं निकाला जा सकता।",
                "नियोक्ता को आपका काटा गया PF (EPF) और ESI जमा करना अनिवार्य है—वेतन से काटकर PF न जमा करना कानूनी अपराध है।",
                "आपको उत्पीड़न-मुक्त सुरक्षित कार्यस्थल (POSH एक्ट) और पात्र महिला कर्मचारियों को 26 सप्ताह के सवेतन मातृत्व अवकाश का अधिकार है।",
            ],
            "mr": [
                "तुमचा नियोक्ता तुमचा कमावलेला पगार किंवा फुल-अँड-फायनल सेटलमेंट मनमानीपणे रोखू शकत नाही.",
                "1 वर्षाच्या सलग सेवेनंतर, पूर्वलिखित नोटीस (किंवा नोटीस पगार) दिल्याशिवाय तुम्हाला कामावरून काढता येत नाही.",
                "नियोक्त्याने तुमचा कापलेला PF (EPF) आणि ESI जमा करणे बंधनकारक आहे—पगारातून कापून PF न भरणे हा गुन्हा आहे.",
                "तुम्हाला सुरक्षित, छळमुक्त कामाच्या ठिकाणाचा (POSH कायदा) आणि पात्र महिला कर्मचाऱ्यांना 26 आठवड्यांच्या पगारी प्रसूती रजेचा हक्क आहे.",
            ],
            "ta": [
                "நீங்கள் உழைத்த சம்பளத்தையோ முழு இறுதித் தொகையையோ (full-and-final settlement) நிறுவனம் தன்னிச்சையாக நிறுத்தி வைக்க முடியாது.",
                "1 ஆண்டு தொடர் பணிக்குப் பிறகு, முன் எழுத்துப்பூர்வ அறிவிப்பு (அல்லது நோட்டீஸ் சம்பளம்) இல்லாமல் உங்களைப் பணியிலிருந்து நீக்க முடியாது.",
                "நிறுவனம் உங்கள் PF (EPF) மற்றும் ESI பிடித்தங்களைக் கட்டாயம் செலுத்த வேண்டும்—சம்பளத்தில் பிடித்துவிட்டு செலுத்தாமல் இருப்பது குற்றமாகும்.",
                "பாதுகாப்பான, துன்புறுத்தலற்ற பணியிடமும் (POSH சட்டம்) தகுதியுள்ள பெண் ஊழியர்களுக்கு 26 வார சம்பளத்துடன் கூடிய மகப்பேறு விடுப்பும் உங்கள் உரிமை.",
            ],
            "bn": [
                "আপনার নিয়োগকর্তা আপনার অর্জিত বেতন বা ফুল-অ্যান্ড-ফাইনাল সেটেলমেন্ট ইচ্ছামতো আটকে রাখতে পারেন না।",
                "১ বছর একটানা কাজের পর, আগাম লিখিত নোটিশ (বা নোটিশ পিরিয়ডের বেতন) ছাড়া আপনাকে চাকরি থেকে বরখাস্ত করা যায় না।",
                "নিয়োগকর্তাকে আপনার কাটা PF (EPF) ও ESI জমা দিতেই হবে—বেতন থেকে কেটে PF জমা না দেওয়া আইনত দণ্ডনীয় অপরাধ।",
                "হয়রানিমুক্ত নিরাপদ কর্মক্ষেত্র (POSH আইন) এবং যোগ্য মহিলা কর্মীদের ২৬ সপ্তাহের সবেতন মাতৃত্বকালীন ছুটির অধিকার আপনার রয়েছে।",
            ],
        },
    },
    {
        "name": "RTI & Civic",
        "forum": "Public Information Officer (PIO) / CIC-SIC / CPGRAMS",
        "portal": "https://rti.gov.in",
        "description": (
            "RTI and Civic, Right to Information Act 2005, seeking government records or work "
            "status from Public Information Officer within 30 days or 48 hours for life and liberty, "
            "first appeal and second appeal to Information Commission, Rs 250 per day penalty on PIO, "
            "delayed ration card, pension, birth certificate, municipal water or road grievance on "
            "CPGRAMS, and DigiLocker traffic challan disputes."
        ),
        "key_rights": {
            "en": [
                "Any Indian citizen can demand official government records, file status, or fund usage details for just ₹10 (free for BPL cardholders).",
                "The government office must reply within 30 days (or 48 hours if it involves life or liberty).",
                "You do not need to give any reason for asking for information under the RTI Act.",
                "If you get no reply or a false reply, you can file a First Appeal and penalize the officer up to ₹25,000.",
            ],
            "hi": [
                "कोई भी भारतीय नागरिक केवल ₹10 शुल्क (BPL कार्डधारकों के लिए मुफ्त) देकर सरकारी रिकॉर्ड, फाइल स्थिति या खर्च का ब्योरा मांग सकता है।",
                "सरकारी कार्यालय को 30 दिनों के भीतर (या जीवन और स्वतंत्रता से जुड़े मामले में 48 घंटों में) जवाब देना अनिवार्य है।",
                "RTI अधिनियम के तहत जानकारी मांगने के लिए आपको कोई कारण बताने की आवश्यकता नहीं है।",
                "जवाब न मिलने या गलत जानकारी मिलने पर आप प्रथम अपील कर सकते हैं और अधिकारी पर ₹25,000 तक का जुर्माना लग सकता है।",
            ],
            "mr": [
                "कोणताही भारतीय नागरिक फक्त ₹10 शुल्कात (BPL कार्डधारकांसाठी मोफत) सरकारी नोंदी, फाइल स्थिती किंवा निधीचा तपशील मागू शकतो.",
                "सरकारी कार्यालयाने 30 दिवसांत (किंवा जीवित व स्वातंत्र्याशी संबंधित असल्यास 48 तासांत) उत्तर देणे बंधनकारक आहे.",
                "RTI कायद्यांतर्गत माहिती मागण्यासाठी तुम्हाला कोणतेही कारण देण्याची गरज नाही.",
                "उत्तर न मिळाल्यास किंवा चुकीची माहिती मिळाल्यास तुम्ही प्रथम अपील करू शकता आणि अधिकाऱ्यावर ₹25,000 पर्यंत दंड होऊ शकतो.",
            ],
            "ta": [
                "எந்தவொரு இந்திய குடிமகனும் வெறும் ₹10 கட்டணத்தில் (BPL அட்டைதாரர்களுக்கு இலவசம்) அரசு ஆவணங்கள், கோப்பு நிலை அல்லது நிதி விவரங்களைக் கோரலாம்.",
                "அரசு அலுவலகம் 30 நாட்களுக்குள் (உயிர் அல்லது சுதந்திரம் தொடர்பானால் 48 மணி நேரத்தில்) பதில் அளிக்க வேண்டும்.",
                "RTI சட்டத்தின் கீழ் தகவல் கேட்க நீங்கள் எந்தக் காரணமும் சொல்லத் தேவையில்லை.",
                "பதில் வரவில்லை என்றாலோ தவறான தகவல் தரப்பட்டாலோ முதல் மேல்முறையீடு செய்யலாம்; அதிகாரிக்கு ₹25,000 வரை அபராதம் விதிக்கப்படலாம்.",
            ],
            "bn": [
                "যেকোনো ভারতীয় নাগরিক মাত্র ₹১০ ফিতে (BPL কার্ডধারীদের জন্য বিনামূল্যে) সরকারি নথি, ফাইলের অবস্থা বা অর্থ ব্যয়ের হিসাব চাইতে পারেন।",
                "সরকারি দপ্তরকে ৩০ দিনের মধ্যে (এবং জীবন বা স্বাধীনতার বিষয়ে ৪৮ ঘণ্টার মধ্যে) উত্তর দিতেই হবে।",
                "RTI আইনের অধীনে তথ্য চাওয়ার জন্য আপনাকে কোনো কারণ দেখাতে হবে না।",
                "উত্তর না পেলে বা ভুল তথ্য দিলে আপনি প্রথম আপিল করতে পারেন এবং সংশ্লিষ্ট কর্মকর্তার ₹২৫,০০০ পর্যন্ত জরিমানা হতে পারে।",
            ],
        },
    },
]


def format_record_for_embedding(record: Dict[str, str]) -> str:
    """Format a legal record as passage text for document embedding."""
    title = record.get("title", "").strip()
    statute_ref = record.get("statute_ref", "").strip()
    text = record.get("text", "").strip()
    return f"{title}\n{statute_ref}\n{text}".strip()


def build_index(batch_size: int = 25) -> None:
    """Embed records and authority anchors using Param 2 Embedding (`is_query=False`)."""
    if not RECORDS_PATH.exists():
        raise FileNotFoundError(
            f"{RECORDS_PATH} not found. Run `python -m src.prepare_data` first."
        )

    with open(RECORDS_PATH, "r", encoding="utf-8") as f:
        records: List[Dict[str, str]] = json.load(f)

    embedder = Param2Embedder()

    print(f"[build_index] Embedding {len(records)} legal records (is_query=False)...")
    record_texts = [format_record_for_embedding(rec) for rec in records]
    record_embeddings = embedder.embed(
        record_texts, is_query=False, batch_size=batch_size, normalize=True
    )
    record_embeddings = l2_normalize(record_embeddings)

    print(f"[build_index] Embedding {len(AUTHORITY_ANCHORS)} authority anchors (is_query=False)...")
    anchor_texts = [
        f"{anchor['name']} — {anchor['forum']}\n{anchor['description']}"
        for anchor in AUTHORITY_ANCHORS
    ]
    anchor_embeddings = embedder.embed(
        anchor_texts, is_query=False, batch_size=len(anchor_texts), normalize=True
    )
    anchor_embeddings = l2_normalize(anchor_embeddings)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, record_embeddings.astype(np.float32))
    np.save(ANCHORS_PATH, anchor_embeddings.astype(np.float32))

    clean_meta = [
        {
            "name": a["name"],
            "forum": a["forum"],
            "portal": a["portal"],
            "description": a["description"],
            "key_rights": a["key_rights"],
        }
        for a in AUTHORITY_ANCHORS
    ]
    with open(ANCHORS_META_PATH, "w", encoding="utf-8") as f:
        json.dump(clean_meta, f, ensure_ascii=False, indent=2)

    print(
        f"[build_index] Saved {EMBEDDINGS_PATH} shape={record_embeddings.shape} "
        f"and {ANCHORS_PATH} shape={anchor_embeddings.shape}"
    )


if __name__ == "__main__":
    build_index()
