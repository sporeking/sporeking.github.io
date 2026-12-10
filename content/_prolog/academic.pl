:- module(academic, [academic_home/3, academic_page/4, route/3]).
:- use_module(library(lists)).

academic_home(Person, Blocks, Tree) :-
    Person = person(Name, Han, _, _, _, _, _),
    append([Name, " · ", Han], Title),
    profile_header(Person, Intro),
    maplist(home_block, Blocks, Sections),
    academic_page(home, Title, [Intro|Sections], Tree).

academic_page(Current, Title, Content, node(html, [lang="en"], [Head, Body])) :-
    Head = node(head, [], [node(meta, [charset="utf-8"], []),
        node(meta, [name="viewport", content="width=device-width, initial-scale=1"], []),
        node(title, [], [text(Title)]), stylesheet('assets/academic-home.css')]),
    findall(Link, nav_link(Current, Link), Links),
    Header = node(header, [], [node(nav, ['aria-label'="Main navigation"], Links)]),
    Body = node(body, [id="top"], [
        node(a, [class="skip", href="#main"], [text("Skip to content")]), Header,
        node(main, [id="main"], Content)]).

% Explicit filenames resolve both on disk and on a web server.
route(home, "Home", "index.html").
route(publication, "Publications", "publication/index.html").
route(projects, "Projects", "projects/index.html").

nav_link(Current, node(a, Attrs, [text(Label)])) :-
    route(Target, Label, Path),
    ( Current == Target -> Attrs = [href="#top", 'aria-current'="page"]
    ; Current == home -> Attrs = [href=Path]
    ; append("../", Path, Relative), Attrs = [href=Relative]
    ).

profile_header(person(Name, Han, Role, Bio, contact(Email, Photo), Affiliation, advisor(Advisor, Url)),
        node(section, ['aria-labelledby'="name"], [Title, Details, Note, Supervisor, node(p, [], [text(Bio)])])) :-
    Title = node(h1, [id="name"], [text(Name), text(" "),
        node(span, [lang="zh"], [text("（"), text(Han), text("）")])]),
    Affiliation = affiliation(University, School, Lab, Location),
    append([University, ", ", Location], Address),
    maplist(line, [Role, School, Lab, Address], Lines),
    Details = node(p, [], Lines),
    Supervisor = node(p, [], [text("Supervisor: "), node(a, [href=Url], [text(Advisor)])]),
    append("mailto:", Email, Mailto),
    Photo = photo(_, Caption),
    Figure = node(figure, [], [
        Photo,
        node(figcaption, [], [text(Caption)])]),
    Note = node(aside, [class="marginnote", 'aria-label'="Contact"], [
        Figure,
        node(div, [], [text("Email: "), node(a, [href=Mailto], [text(Email)])])]).

line(Chars, node(span, [class="line"], [text(Chars)])).

home_block(research(Topics), node(section, [id="research"], [
        node(h2, [], [text("Research Interests")]), node(ul, [], Items)])) :-
    maplist(topic_item, Topics, Items).
home_block(experience(Jobs), node(section, [id="experience"], [
        node(h2, [], [text("Experience")])|Entries])) :-
    maplist(job_entry, Jobs, Entries).

topic_item(topic(_, Summary), node(li, [], [text(Summary)])).

job_entry(job(Period, Company, Role, Detail), node(div, [], [
    node(p, [class="job"], [node(span, [], [node(strong, [], [text(Company)]), text(" · "), text(Role)]),
        node(em, [], [text(Period)])]), node(p, [], [text(Detail)])])).
