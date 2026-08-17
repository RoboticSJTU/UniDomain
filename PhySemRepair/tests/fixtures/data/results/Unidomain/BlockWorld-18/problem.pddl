(define (problem problem_name)
       (:domain domain_name)
       (:objects
			4 robot red blue 2 green yellow 3 table1 1
       )
       (:init
			(on 1 4)
			(on_table 4 table1)
			(on yellow red)
			(table table1)
			(on 2 1)
			(on green blue)
			(on 3 2)
			(on red green)
			(clear yellow)
			(hand_free robot)
			(on blue 3)
       )
       (:goal
            (and (on green red) (on red blue) (on blue yellow) (on_table yellow table1) (on 1 2) (on 2 3) (on 3 4) (on_table 4 table1) (clear green) (clear 1))
       )
)
