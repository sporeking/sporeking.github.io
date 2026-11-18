:- module(home, [home_page/1, write_home/1]).
:- use_module(profile).
:- use_module(academic).
:- use_module(html).
:- use_module(library(pio)).

home_page(Tree) :-
    profile(Person),
    findall(Topic, research_topic(Topic), Topics),
    findall(Job, experience(Job), Jobs),
    academic_home(Person, [research(Topics), experience(Jobs)], Tree).

% Run from the repository root so the renderer can read the theme stylesheet.
write_home(Path) :-
    home_page(Tree),
    phrase_to_file(document(Tree), Path).
