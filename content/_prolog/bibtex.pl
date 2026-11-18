:- module(bibtex, [read_bib/2]).
:- use_module(library(charsio)).
:- use_module(library(lists), [memberchk/2, maplist/3]).
:- use_module(library(pio)).

% read_bib(+Path, -Entries). A literal-only subset with brace-delimited entries.
% Types and field names are lowercase atoms. Keys and value text retain case.
read_bib(Path, Entries) :-
    (   phrase_from_file(database(Parsed), Path)
    ->  Entries = Parsed
    ;   throw(error(syntax_error(bibtex), read_bib(Path, _)))
    ).

database(Entries) --> layout, records(Entries).

records(Entries) --> "@", !, name(Type), layout, "{", record(Type, Entries).
records([]) --> [].

record(comment, Entries) --> !, literal('}', _, []), database(Entries).
record(Type, [entry(Type, Key, Fields)|Entries]) -->
    { Type \= string, Type \= preamble },
    layout, token(Cs), { atom_chars(Key, Cs) }, layout, ",", layout,
    fields(Fields), database(Entries).

fields([]) --> "}", !.
fields([Name-Value|Fields]) -->
    name(Name), layout, "=", layout, value(Value), layout, more_fields(Fields).

more_fields(Fields) --> ",", !, layout, fields(Fields).
more_fields([]) --> "}".

value(Cs) --> "{", !, literal('}', Cs, []).
value(Cs) --> "\"", !, literal('"', Cs, []).
value([C|Cs]) --> [C], { char_type(C, decimal_digit) }, digits(Cs).

digits([C|Cs]) --> [C], { char_type(C, decimal_digit) }, !, digits(Cs).
digits([]) --> [].

% Consume the closing delimiter. Difference lists keep nested braces in the
% output without copying each group. A backslash and its next char stay literal.
literal(End, Tail, Tail) --> [End], !.
literal(End, ['\\',C|Cs], Tail) --> "\\", !, [C], literal(End, Cs, Tail).
literal(End, ['{'|Cs], Tail) --> "{", !,
    literal('}', Cs, ['}'|Rest]), literal(End, Rest, Tail).
literal(End, [C|Cs], Tail) --> [C], { C \= '}' }, literal(End, Cs, Tail).

name(Name) --> token(Cs), { maplist(lower_ascii, Cs, Lower), atom_chars(Name, Lower) }.

lower_ascii(C, Lower) :-
    ( C @>= 'A', C @=< 'Z' -> char_code(C, N), M is N + 32, char_code(Lower, M)
    ; Lower = C
    ).

token([C|Cs]) --> [C], { token_char(C) }, token_tail(Cs).
token_tail([C|Cs]) --> [C], { token_char(C) }, !, token_tail(Cs).
token_tail([]) --> [].

token_char(C) :- char_type(C, alnum), !.
token_char(C) :- memberchk(C, "_:-./+").

layout --> [C], { char_type(C, whitespace) }, !, layout.
layout --> "%", !, line_comment, layout.
layout --> [].

line_comment --> [C], { memberchk(C, "\r\n") }, !.
line_comment --> [_], !, line_comment.
line_comment --> [].
