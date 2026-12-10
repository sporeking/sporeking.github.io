:- module(profile, [profile/1, research_topic/1, experience/1, publication_name/1]).

profile(person(
    "Jiong-Da Wang", "王炯达", "PhD Student · LAMDA Group",
    "My research interests lie in neuro-symbolic learning, with a focus on agents that combine logic programming and machine learning.",
    contact("wangjd@lamda.nju.edu.cn",
        photo('assets/photo1.jpg', "Taken in Vienna in October 2026, with St. Stephen's Cathedral in the background.")),
    affiliation("Nanjing University", "School of Intelligence Science and Technology",
        "State Key Laboratory of Novel Software Technology", "Suzhou, China"),
    advisor("Wang-Zhou Dai", "https://daiwz.net/")
)).

research_topic(topic("Logic programming for agents",
    "Building neuro-symbolic agents that reason with logic programs.")).
research_topic(topic("Learning from noisy data",
    "Combining sub-symbolic and symbolic machine learning when the underlying observations are noisy.")).

experience(job("Apr – Aug 2026", "Baiont Quant", "Machine Learning Algorithm Engineer",
    "Researched machine learning applications in quantitative trading and developed an agent-based analysis platform.")).

% Full names used in published author lists.
publication_name("Jiong-Da Wang").
publication_name("Jiongda Wang").
