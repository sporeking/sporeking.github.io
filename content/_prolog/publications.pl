:- module(publications, [publication_entries/1]).
:- use_module(bibtex, [read_bib/2]).
:- use_module(profile, [publication_name/1]).
:- use_module(library(charsio), [char_type/2]).
:- use_module(library(dcgs)).
:- use_module(library(lists)).
:- use_module(library(pairs), [pairs_values/2]).

publication_entries(Nodes) :-
    read_bib('content/publication/papers.bib', Entries),
    maplist(citation, Entries, Pairs),
    keysort(Pairs, Sorted), reverse(Sorted, NewestFirst), pairs_values(NewestFirst, Nodes).

citation(entry(_, Key, Fields), Year-Node) :-
    required(Key, Fields, author, Authors),
    required(Key, Fields, title, RawTitle), plain_text(RawTitle, Title),
    required(Key, Fields, year, Year),
    split_outer(Authors, " and ", Names),
    phrase(author_nodes(Names), AuthorNodes),
    phrase(details(Fields, Year), VenueAndLink),
    append(AuthorNodes, VenueAndLink, Rest),
    Node = node(li, [], [node(strong, [], [text(Title)]), text(". ")|Rest]).

required(Key, Fields, Name, Value) :-
    ( member(Name-Raw, Fields), words_normalized(Raw, Value), Value = [_|_] -> true
    ; throw(error(missing_bib_field(Key, Name), publication_entries/1)) ).

details(Fields, Year) -->
    ( { member(booktitle-V, Fields) ; member(journal-V, Fields) } ->
        { plain_text(V, Venue) }, [text(". "), node(em, [], [text(Venue)])]
    ; [] ),
    ( { member(volume-Vol, Fields), plain_text(Vol, Volume) } -> [text(", "), text(Volume)] ; [] ),
    ( { member(note-N, Fields), plain_text(N, Note) } -> [text(", "), text(Note)] ; [] ),
    ( { member(pages-P, Fields), plain_text(P, Pages) } -> [text(", pp. "), text(Pages)] ; [] ),
    [text(" ("), text(Year), text(").")],
    ( { member(doi-D, Fields), plain_text(D, DOI), DOI = [_|_], append("https://doi.org/", DOI, URL) } ->
        [text(" DOI: "), node(a, [href=URL], [text(DOI)])]
    ; { member(url-U, Fields), plain_text(U, URL), (append("https://", _, URL) ; append("http://", _, URL)) } ->
        [text(" "), node(a, [href=URL], [text("Link")])]
    ; [] ).

author_nodes([Name|Names]) -->
    { split_outer(Name, ",", Parts), display_name(Parts, Display),
      ( publication_name(Display) -> Node = node(strong, [class="author-self"], [text(Display)])
      ; Node = text(Display) ) },
    [Node],
    ( { Names = [] } -> [] ; { Names = [_] } -> [text(" and ")], author_nodes(Names)
    ; [text(", ")], author_nodes(Names) ).

display_name([Raw], Name) :- plain_text(Raw, Name).
display_name([Family, Given], Name) :- append([Given, " ", Family], Raw), plain_text(Raw, Name).
display_name([Family, Suffix, Given], Name) :-
    append([Given, " ", Family, ", ", Suffix], Raw), plain_text(Raw, Name).

% A protected organization such as {Research and Development} is one author.
split_outer(Cs, Sep, [Part|Parts]) :-
    phrase(until_separator(Sep, 0, Part), Cs, Tail),
    ( Tail = [] -> Parts = [] ; append(Sep, More, Tail), split_outer(More, Sep, Parts) ).

until_separator(Sep, 0, [], Input, Input) :- append(Sep, _, Input), !.
until_separator(Sep, Depth, [C|Cs]) --> [C], !,
    { ( C == '{' -> Next is Depth + 1 ; C == '}' -> Next is Depth - 1 ; Next = Depth ) },
    until_separator(Sep, Next, Cs).
until_separator(_, _, []) --> [].

plain_text(Raw, Text) :- phrase(printable(Raw), Chars), words_normalized(Chars, Text).
printable([]) --> [].
printable(['\\',C|Cs]) --> { member(C, "&%_#${}") }, !, [C], printable(Cs).
printable(['-','-'|Cs]) --> !, "–", printable(Cs).
printable([C|Cs]) --> { member(C, "{}") }, !, printable(Cs).
printable([C|Cs]) --> [C], printable(Cs).

words_normalized(Cs, Clean) :- phrase(normalized(Cs, start), Clean).
normalized([], _) --> [].
normalized([C|Cs], State) -->
    ( { char_type(C, whitespace) } ->
        ( { State = start } -> normalized(Cs, start) ; normalized(Cs, gap) )
    ; ( { State = gap } -> " " ; [] ), [C], normalized(Cs, word) ).
