:- module(projects, [project/4, uses/2, project_link/3, example/2]).

% project(Id, Title, Description, SourceURL).
project(scryneuro, "ScryNeuro",
    "A bridge between Scryer Prolog and Python for embedding neural predicates in logic programs.",
    "https://github.com/sporeking/ScryNeuro").
project(njuis_students, "NJUIS-Students.github.io",
    "An independent wiki created and maintained by students at Nanjing University's School of Intelligent Science and Technology.",
    "https://njuis-students.github.io/").

project_link(njuis_students, "School of Intelligent Science and Technology", "https://is.nju.edu.cn/").

% The basic example from the original project page, rendered as plain code.
example(scryneuro, ":- op(700, xfx, :=).\n:- use_module('prolog/scryer_py').\n\nbasic :-\n    py_init,\n    X := py_eval(\"1 + 2\"),\n    py_to_int(X, Val),\n    format(\"Result: ~d~n\", [Val]),\n    py_free(X),\n    py_finalize.\n\n% Result: 3").

uses(scryneuro, scryer_prolog).
uses(scryneuro, python).
