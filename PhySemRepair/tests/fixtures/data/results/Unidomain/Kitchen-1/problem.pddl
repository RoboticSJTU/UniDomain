(define (problem problem_name)
       (:domain domain_name)
       (:objects
			bowl1 pot1 robot1 lid1 egg1 corn1 table1
       )
       (:init
			(clear bowl1)
			(hand_free robot1)
			(clear lid1)
			(bowl bowl1)
			(on_table pot1 table1)
			(in_pot corn1 pot1)
			(table table1)
			(lid lid1)
			(on_table bowl1 table1)
			(pot pot1)
			(in_pot egg1 pot1)
			(on lid1 pot1)
       )
       (:goal
            (and (in_bowl egg1 bowl1) (on_table corn1 table1))
       )
)
