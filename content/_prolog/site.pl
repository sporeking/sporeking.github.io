:- module(site, [write_site/1]).
:- use_module(academic).
:- use_module(home).
:- use_module(html).
:- use_module(publications).
:- use_module(projects).
:- use_module(library(lists)).
:- use_module(library(pio)).

% Call from the repository root. Make creates Root and its route directories.
write_site(Root) :-
    maplist(write_route(Root), [home, publication, projects]).

write_route(Root, Page) :-
    route(Page, _, Relative),
    atom_chars(RelativeAtom, Relative),
    atom_concat(Root, '/', Prefix),
    atom_concat(Prefix, RelativeAtom, Path),
    page_tree(Page, Tree),
    phrase_to_file(document(Tree), Path).

page_tree(home, Tree) :- home_page(Tree).
page_tree(publication, Tree) :-
    publication_entries(Entries),
    detail_page(publication, [node(ul, [], Entries)], Tree).
page_tree(projects, Tree) :-
    findall(Entry, project_entry(Entry), Entries),
    detail_page(projects, Entries, Tree).

detail_page(Page, Entries, Tree) :-
    route(Page, Title, _),
    academic_page(Page, Title, [node(h1, [], [text(Title)])|Entries], Tree).

project_entry(node(section, [], [node(h2, [], [node(a, [href=URL], [text(Name)])]),
        node(p, [], [text(Description)])|Details])) :-
    project(Id, Name, Description, URL),
    findall(Detail, project_detail(Id, Detail), Details).

project_detail(Id, node(p, [], [node(a, [href=URL], [text(Label)])])) :-
    project_link(Id, Label, URL).
project_detail(Id, node(details, [], [node(summary, [], [text("Prolog example")]),
        node(pre, [], [node(code, [], [text(Code)])])])) :-
    example(Id, Code).
