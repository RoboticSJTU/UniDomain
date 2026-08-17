(define (problem problem_name)
       (:domain domain_name)
       (:objects
			drawer_green robot1 drawer_blue drawer_orange drawer_yellow book_white rack1
			table1 book_pink tissue1
       )
       (:init
			(on_rack book_white rack1)
			(hand_free robot1)
			(clear book_pink)
			(clear tissue1)
			(drawer drawer_blue)
			(table table1)
			(rack rack1)
			(not (is_open drawer_yellow))
			(drawer drawer_orange)
			(drawer drawer_green)
			(clear book_white)
			(drawer drawer_yellow)
			(in_drawer tissue1 drawer_yellow)
			(on_rack book_pink rack1)
       )
       (:goal
            (and (on_table tissue1 table1) (on book_white book_pink))
       )
)
