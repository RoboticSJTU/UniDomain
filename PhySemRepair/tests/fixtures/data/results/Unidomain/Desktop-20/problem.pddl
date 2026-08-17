(define (problem problem_name)
       (:domain domain_name)
       (:objects
			tissue1 drawer_darkgreen book_bread robot1 drawer_orange book_paris
			drawer_yellow book_patisserie book_jam table1 drawer_teal
       )
       (:init
			(drawer drawer_yellow)
			(in_drawer tissue1 drawer_yellow)
			(drawer drawer_teal)
			(on_table book_jam table1)
			(clear book_bread)
			(clear tissue1)
			(clear book_jam)
			(drawer drawer_orange)
			(clear book_paris)
			(on_table book_bread table1)
			(on_table book_patisserie table1)
			(drawer drawer_darkgreen)
			(clear book_patisserie)
			(hand_free robot1)
			(table table1)
			(on_table book_paris table1)
       )
       (:goal
            (and (on_table tissue1 table1) (on book_paris book_patisserie))
       )
)
