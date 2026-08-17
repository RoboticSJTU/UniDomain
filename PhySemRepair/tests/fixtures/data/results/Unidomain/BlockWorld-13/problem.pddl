(define (problem problem_name)
       (:domain domain_name)
       (:objects
			robot red blue green yellow orange purple table1
       )
       (:init
			(clear purple)
			(on yellow red)
			(table table1)
			(on green blue)
			(on_table blue table1)
			(on purple yellow)
			(on orange green)
			(hand_free robot)
			(on red orange)
       )
       (:goal
            (and (on purple orange) (on orange blue) (on blue green) (on green yellow) (on yellow red) (on_table red table1) (clear purple))
       )
)
