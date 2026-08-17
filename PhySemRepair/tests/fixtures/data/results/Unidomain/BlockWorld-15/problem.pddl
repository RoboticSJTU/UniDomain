(define (problem problem_name)
       (:domain domain_name)
       (:objects
			red blue robot1 green yellow orange purple table1
       )
       (:init
			(hand_free robot1)
			(on_table green table1)
			(on orange purple)
			(clear red)
			(table table1)
			(on blue yellow)
			(on yellow green)
			(on red orange)
			(on purple blue)
       )
       (:goal
            (and (on purple orange) (on orange blue) (on blue green) (on green yellow) (on yellow red) (on_table red table1) (clear purple))
       )
)
