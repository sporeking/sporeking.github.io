:- module(html, [document//1]).
:- use_module(library(dcgs)).
:- use_module(library(charsio), [chars_base64/3]).
:- use_module(library(pio)).

% Element and attribute names come from templates. Text and values are escaped.
document(Tree) --> "<!doctype html>\n", element(Tree), "\n".

element(text(Chars)) --> escaped(Chars).
element(stylesheet(Path)) -->
    { phrase_from_file(seq(Css), Path) },
    "<style>\n", seq(Css), "</style>\n".
% Embed the local JPEG so the single-file preview works offline.
element(photo(Path, Alt)) -->
    { phrase_from_file(seq(Bytes), Path, [type(binary)]),
      chars_base64(Bytes, Encoded, []) },
    "<img src=\"data:image/jpeg;base64,", seq(Encoded), "\"", attributes([alt=Alt]), ">".
element(node(Tag, Attrs, Children)) -->
    { atom_chars(Tag, Name) }, "<", seq(Name), attributes(Attrs), ">",
    ( { Tag = meta } -> { Children = [] }
    ; elements(Children), "</", seq(Name), ">"
    ).

elements([]) --> [].
elements([Child|Rest]) --> element(Child), elements(Rest).

attributes([]) --> [].
attributes([Key=Chars|Rest]) -->
    { atom_chars(Key, Name) }, " ", seq(Name), "=\"", escaped(Chars), "\"",
    attributes(Rest).

escaped([]) --> [].
escaped([Char|Rest]) --> entity(Char), escaped(Rest).
entity('&') --> !, "&amp;".
entity('<') --> !, "&lt;".
entity('>') --> !, "&gt;".
entity('"') --> !, "&quot;".
entity(Char) --> [Char].
